# coding=utf-8
"""
audfprint_fast.py

Compiled matching for audfprint (numba). Gives exactly the same rows as
HashTable.get_hits() + Matcher._best_count_ids() + Matcher._approx_match_counts(),
without building the hit matrix nor scanning it once per reference.

For a song-length query, one .pklz gives around a million table entries
(hits). Here:
  1. one pass over the table counts the hits of each reference and keeps
     every hit (reference, time skew) in two compact arrays; the table rows
     of the next query hashes are prefetched while the current one is read
     (the table is hundreds of MB: waiting for memory was most of the time);
  2. the hits of the references that can still give a result (more than
     threshcount hits) are dealt per reference (counting sort);
  3. a small hash count per reference (in cache) tells if one time skew
     holds more than threshcount hits; only those references are sorted
     and go through the usual per-reference loop.

If numba is missing, AVAILABLE is False and audfprint_match uses its numpy code.
Set AUDFPRINT_NO_NUMBA=1 to force the numpy code.
"""
from __future__ import division, print_function

import os

import numpy as np

AVAILABLE = False
if not os.environ.get("AUDFPRINT_NO_NUMBA"):
    try:
        import numba
        AVAILABLE = True
    except ImportError:
        AVAILABLE = False

PREFETCH_AHEAD = 12     # query hashes read in advance

if AVAILABLE:
    try:
        from numba import types as _types
        from numba.extending import intrinsic as _intrinsic
        from llvmlite import ir as _ir

        @_intrinsic
        def _prefetch(typingctx, arr, index):
            """ Ask the CPU to bring arr[index] into its cache (no result). """
            sig = _types.void(arr, index)

            def codegen(context, builder, signature, args):
                ary = context.make_array(signature.args[0])(context, builder, args[0])
                ptr = builder.gep(ary.data, [args[1]])
                i8p = _ir.IntType(8).as_pointer()
                i32 = _ir.IntType(32)
                fn = builder.module.declare_intrinsic(
                    "llvm.prefetch", fnty=_ir.FunctionType(_ir.VoidType(), [i8p, i32, i32, i32]))
                builder.call(fn, [builder.bitcast(ptr, i8p), _ir.Constant(i32, 0),
                                  _ir.Constant(i32, 3), _ir.Constant(i32, 1)])
            return sig, codegen
    except Exception:  # older numba / llvmlite: no prefetch, same results
        @numba.njit(cache=True)
        def _prefetch(arr, index):
            pass

    @numba.njit(cache=True, nogil=True)
    def _total_hits(counts, depth, hashmask, qhashes):
        total = 0
        for i in range(qhashes.shape[0]):
            c = np.int64(counts[qhashes[i] & hashmask])
            total += depth if c > depth else c
        return total

    @numba.njit(cache=True, nogil=True)
    def _scan(table, counts, depth, timebits, timemask, hashmask,
              qtimes, qhashes, rawcounts, hitids, hitskews, ahead):
        """ Hits per reference, every hit (reference, skew), smallest skew.
            table is the hash table flattened (row of hash h at h * depth). """
        minskew = np.int64(1) << 62
        nhits = 0
        nids = rawcounts.shape[0]
        nq = qhashes.shape[0]
        for i in range(nq):
            if i + ahead < nq:
                nxt = qhashes[i + ahead] & hashmask
                _prefetch(counts, nxt)
                _prefetch(table, nxt * depth)
            hash_ = qhashes[i] & hashmask
            c = np.int64(counts[hash_])
            if c > depth:
                c = depth
            time_ = qtimes[i]
            base = hash_ * depth
            for j in range(c):
                val = np.int64(table[base + j])
                id_ = (val >> timebits) - 1
                skew = (val & timemask) - time_
                if 0 <= id_ < nids:
                    rawcounts[id_] += 1
                hitids[nhits] = id_
                hitskews[nhits] = np.int32(skew)
                if skew < minskew:
                    minskew = skew
                nhits += 1
        return nhits, minskew

    @numba.njit(cache=True, nogil=True)
    def _deal(hitids, hitskews, nhits, offsets, minskew, out):
        """ Skews (minus minskew) of the kept references, grouped per reference. """
        nids = offsets.shape[0]
        fill = np.zeros(nids, np.int64)
        for k in range(nhits):
            id_ = hitids[k]
            if 0 <= id_ < nids and offsets[id_] >= 0:
                out[offsets[id_] + fill[id_]] = np.int32(hitskews[k] - minskew)
                fill[id_] += 1

    @numba.njit(cache=True, nogil=True)
    def _bins(out, offsets, lengths, kept, threshcount,
              uskews, ucounts, ustart, ulen, hkeys, hcounts, hstamp):
        """ For each kept reference whose busiest skew holds more than
            threshcount hits: its distinct skews (sorted) and their counts. """
        pos = 0
        stamp = hstamp[0]
        cap = hkeys.shape[0]
        for k in range(kept.shape[0]):
            id_ = kept[k]
            a = offsets[id_]
            n = lengths[id_]
            size = 16
            while size < 2 * n and size < cap:
                size <<= 1
            mask = size - 1
            stamp += 1
            over = False
            for i in range(n):
                v = out[a + i]
                slot = ((v * 2654435761) >> 5) & mask
                while True:
                    if hstamp[slot] != stamp:
                        hstamp[slot] = stamp
                        hkeys[slot] = v
                        hcounts[slot] = 1
                        if threshcount < 1:
                            over = True
                        break
                    if hkeys[slot] == v:
                        hcounts[slot] += 1
                        if hcounts[slot] > threshcount:
                            over = True
                        break
                    slot = (slot + 1) & mask
                if over:
                    break
            if not over:
                continue
            sl = np.sort(out[a:a + n])
            start = pos
            m = 0
            i = 0
            while i < n:
                j = i + 1
                while j < n and sl[j] == sl[i]:
                    j += 1
                uskews[pos] = sl[i]
                ucounts[pos] = j - i
                pos += 1
                m += 1
                i = j
            ustart[id_] = start
            ulen[id_] = m
        hstamp[0] = stamp
        return pos


_BUFFERS = {}


def _buffer(name, size, dtype):
    """ Work arrays kept between queries (no re-allocation for every query). """
    buf = _BUFFERS.get(name)
    if buf is None or len(buf) < size or buf.dtype != dtype:
        buf = np.empty(max(size, 1024), dtype)
        _BUFFERS[name] = buf
    return buf[:size]


def _hash_buffers(cap):
    bufs = _BUFFERS.get("hash")
    if bufs is None or len(bufs[0]) < cap:
        bufs = (np.zeros(cap, np.int64), np.zeros(cap, np.int64), np.zeros(cap, np.int64))
        _BUFFERS["hash"] = bufs
    return bufs


def match_counts(matcher, ht, hashes, keep_local_maxes):
    """ Same rows as Matcher.match_hashes() in approximate mode, before its final sort. """
    results = np.zeros((0, 7), np.int32)
    hashes = np.asarray(hashes)
    if hashes.size == 0:
        return results
    hashes = hashes.reshape(-1, 2)
    qtimes = np.ascontiguousarray(hashes[:, 0], dtype=np.int64)
    qhashes = np.ascontiguousarray(hashes[:, 1], dtype=np.int64)
    table = ht.table
    if not table.flags.c_contiguous:
        table = np.ascontiguousarray(table)
    table = table.reshape(-1)
    counts = np.ascontiguousarray(ht.counts)
    depth = int(ht.depth)
    timebits = int(ht.maxtimebits)
    timemask = (1 << timebits) - 1
    hashmask = (1 << int(ht.hashbits)) - 1
    nids = max(len(ht.names), len(ht.hashesperid)) + 1
    total = _total_hits(counts, depth, hashmask, qhashes)
    if total == 0:
        return results
    rawcounts = np.zeros(nids, np.int64)
    hitids = _buffer("ids", total, np.int32)
    hitskews = _buffer("skews", total, np.int32)
    nhits, minskew = _scan(table, counts, depth, timebits, timemask, hashmask,
                           qtimes, qhashes, rawcounts, hitids, hitskews, PREFETCH_AHEAD)
    ids, idcounts = matcher._best_ids_from_counts(rawcounts, np.int32, ht)
    ids64 = np.asarray(ids).astype(np.int64)
    valid = (ids64 >= 0) & (ids64 < nids)
    wanted = np.zeros(nids, bool)
    wanted[ids64[valid]] = True
    kept = np.flatnonzero(wanted & (rawcounts > matcher.threshcount))
    if len(kept) == 0:
        return results
    lengths = np.zeros(nids, np.int64)
    lengths[kept] = rawcounts[kept]
    offsets = np.full(nids, -1, np.int64)
    offsets[kept] = np.cumsum(lengths[kept]) - lengths[kept]
    out = _buffer("out", int(lengths[kept].sum()), np.int32)
    _deal(hitids, hitskews, nhits, offsets, minskew, out)
    uskews = _buffer("uskews", len(out), np.int32)
    ucounts = _buffer("ucounts", len(out), np.int32)
    ustart = np.zeros(nids, np.int64)
    ulen = np.zeros(nids, np.int64)
    cap = 16
    while cap < 2 * int(lengths.max()):
        cap <<= 1
    hkeys, hcounts, hstamp = _hash_buffers(cap)
    _bins(out, offsets, lengths, kept.astype(np.int64), int(matcher.threshcount),
          uskews, ucounts, ustart, ulen, hkeys, hcounts, hstamp)
    # The usual per-reference loop of Matcher._approx_match_counts(),
    # for the references that have a skew above threshcount.
    results = np.zeros((len(ids), 7), np.int32)
    nresults = 0
    minskew = int(minskew)
    for urank in np.flatnonzero(valid).tolist():
        id_ = int(ids64[urank])
        n = int(ulen[id_])
        if n == 0:
            continue
        a = int(ustart[id_])
        skews = uskews[a:a + n]
        bincounts = np.zeros(int(skews[-1]) + 1, np.intp)
        bincounts[skews] = ucounts[a:a + n]
        filtered_bincounts = keep_local_maxes(bincounts)
        found_this_id = 0
        rawcount = idcounts[urank]
        while True:
            mode = np.argmax(filtered_bincounts)
            if filtered_bincounts[mode] <= matcher.threshcount:
                break
            count = np.sum(bincounts[max(0, mode - matcher.window):
                                     (mode + matcher.window + 1)])
            results[nresults, :] = [id_, count, mode + minskew, rawcount,
                                    urank, 0, 0]
            nresults += 1
            if nresults >= results.shape[0]:
                results = np.vstack([results, np.zeros(results.shape, np.int32)])
            filtered_bincounts[max(0, mode - matcher.window):
                               (mode + matcher.window + 1)] = 0
            found_this_id += 1
            if found_this_id > matcher.max_alignments_per_id:
                break
    return results[:nresults, :]

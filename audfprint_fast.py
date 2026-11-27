# coding=utf-8
"""
audfprint_fast.py

Compiled code for audfprint (numba), giving exactly the same results.

Fingerprinting: the peak pruning and the landmark pairing of
Analyzer.find_peaks() / peaks2landmarks(), and the store / merge loops of
HashTable, were Python loops. Same peaks, landmarks, hashes and tables
(same files, readable by any audfprint); the random choices for full
buckets still use the same Python / numpy random calls, in the same order.

Matching: gives exactly the same rows as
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

If numba is missing, AVAILABLE is False and the Python / numpy code is used.
Set AUDFPRINT_NO_NUMBA=1 to force it.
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

    # ---------- fingerprint creation ----------

    @numba.njit(cache=True, nogil=True)
    def _spread(thresh, spv, srows, pos, val):
        """ thresh = np.maximum(thresh, val * spv[srows - pos + k]) """
        off = srows - pos
        for k in range(srows):
            cand = val * spv[off + k]
            cur = thresh[k]
            if not (cur >= cand or cur != cur):
                thresh[k] = cand

    @numba.njit(cache=True, nogil=True)
    def _prune_peaks(sgt, fthresh, bthresh, spv, a_dec, maxpks):
        """ Analyzer._decaying_threshold_fwd_prune(), then
            _decaying_threshold_bwd_prune_peaks(), then the peak list of
            find_peaks(). sgt is the spectrogram as (frames, bins). """
        scols, srows = sgt.shape
        peaks = np.zeros((scols, srows), np.uint8)
        vals = np.empty(srows)
        poss = np.empty(srows, np.int64)
        used = np.zeros(srows, np.bool_)
        # forward pass
        thresh = fthresh.copy()
        for col in range(scols):
            s = sgt[col]
            nc = 0
            for i in range(srows):
                v = s[i]
                # locmax(s) & (s > thresh)
                if i > 0 and not (v >= s[i - 1]):
                    continue
                if i + 1 < srows and s[i + 1] >= v:
                    continue
                if v > thresh[i]:
                    vals[nc] = v
                    poss[nc] = i
                    nc += 1
            # the maxpks largest (value, bin)
            for _ in range(min(nc, maxpks)):
                best = -1
                for j in range(nc):
                    if used[j]:
                        continue
                    if (best < 0 or vals[j] > vals[best]
                            or (vals[j] == vals[best] and poss[j] > poss[best])):
                        best = j
                used[best] = True
                _spread(thresh, spv, srows, poss[best], vals[best])
                peaks[col, poss[best]] = 1
            for j in range(nc):
                used[j] = False
            for k in range(srows):
                thresh[k] *= a_dec
        # backward pass
        thresh = bthresh.copy()
        for col in range(scols, 0, -1):
            c = col - 1
            n = 0
            for i in range(srows):
                if peaks[c, i] != 0:
                    vals[n] = sgt[c, i]
                    poss[n] = i
                    n += 1
            # sorted by (value, bin), largest first
            for a in range(1, n):
                v = vals[a]
                p = poss[a]
                b = a - 1
                while b >= 0 and (vals[b] < v or (vals[b] == v and poss[b] < p)):
                    vals[b + 1] = vals[b]
                    poss[b + 1] = poss[b]
                    b -= 1
                vals[b + 1] = v
                poss[b + 1] = p
            for a in range(n):
                v = vals[a]
                p = poss[a]
                if v >= thresh[p]:
                    _spread(thresh, spv, srows, p, v)
                    if col < scols:
                        peaks[col, p] = 0
                else:
                    peaks[c, p] = 0
            for k in range(srows):
                thresh[k] = a_dec * thresh[k]
        # peak list, by frame then bin
        n = 0
        for col in range(scols):
            for i in range(srows):
                if peaks[col, i] != 0:
                    n += 1
        cols = np.empty(n, np.int64)
        bins = np.empty(n, np.int64)
        n = 0
        for col in range(scols):
            for i in range(srows):
                if peaks[col, i] != 0:
                    cols[n] = col
                    bins[n] = i
                    n += 1
        return cols, bins

    @numba.njit(cache=True, nogil=True)
    def _landmarks(cols, bins, mindt, targetdt, targetdf, maxpairs):
        """ Analyzer.peaks2landmarks() for peaks sorted by frame (cols >= 0). """
        n = cols.shape[0]
        out = np.empty((n * max(maxpairs, 0), 4), np.int64)
        if n == 0:
            return out
        scols = cols[n - 1] + 1
        start = np.zeros(scols + 1, np.int64)
        for i in range(n):
            start[cols[i] + 1] += 1
        for col in range(scols):
            start[col + 1] += start[col]
        m = 0
        for col in range(scols):
            hi = min(scols, col + targetdt)
            for i in range(start[col], start[col + 1]):
                peak = bins[i]
                pairs = 0
                for col2 in range(col + mindt, hi):
                    if pairs < maxpairs:
                        for j in range(start[col2], start[col2 + 1]):
                            if abs(bins[j] - peak) < targetdf:
                                if pairs < maxpairs:
                                    out[m, 0] = col
                                    out[m, 1] = peak
                                    out[m, 2] = bins[j]
                                    out[m, 3] = col2 - col
                                    m += 1
                                    pairs += 1
        return out[:m]

    @numba.njit(cache=True, nogil=True)
    def _store(table, counts, depth, hashmask, timemask, idval,
               times, hashes, full):
        """ HashTable.store() for the hashes whose bucket has room; the
            others (bucket full) are listed in order in full (hash, count, val)
            for the random replacement. """
        nfull = 0
        for i in range(hashes.shape[0]):
            hash_ = hashes[i] & hashmask
            count = np.int64(counts[hash_])
            val = idval + (times[i] & timemask)
            if count < depth:
                table[hash_, count] = val
            else:
                full[nfull, 0] = hash_
                full[nfull, 1] = count
                full[nfull, 2] = val
                nfull += 1
            counts[hash_] = count + 1
        return nfull

    @numba.njit(cache=True, nogil=True)
    def _merge(table, counts, depth, httable, htcounts, idoffset, full):
        """ HashTable.merge() for the buckets that keep all their values; the
            others (more than depth values) are listed in full, in order. """
        width = table.shape[1]
        htwidth = httable.shape[1]
        nfull = 0
        for hash_ in range(htcounts.shape[0]):
            htcount = np.int64(htcounts[hash_])
            if htcount == 0:
                continue
            a = min(np.int64(counts[hash_]), width)
            b = min(htcount, htwidth)
            if a + b > depth:
                full[nfull] = hash_
                nfull += 1
                continue
            for k in range(b):
                table[hash_, a + k] = (np.int64(httable[hash_, k]) + idoffset) & 0xFFFFFFFF
            counts[hash_] = a + b
        return nfull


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


def _is_int(x):
    return isinstance(x, (int, np.integer)) and not isinstance(x, bool)


def prune_peaks(sgram, fthresh, bthresh, spvals, a_dec, maxpksperframe):
    """ Same peak list as the two pruning passes of Analyzer.find_peaks(),
        or None when the compiled code can't be used (then use the Python code). """
    if not (AVAILABLE and _is_int(maxpksperframe) and maxpksperframe >= 0
            and np.isfinite(a_dec) and np.all(np.isfinite(sgram))
            and sgram.ndim == 2 and sgram.shape[0] > 0 and sgram.shape[1] > 0
            and len(spvals) == 2 * sgram.shape[0] + 1):
        return None
    cols, bins = _prune_peaks(np.ascontiguousarray(sgram.T, dtype=np.float64),
                              np.ascontiguousarray(fthresh, dtype=np.float64),
                              np.ascontiguousarray(bthresh, dtype=np.float64),
                              np.ascontiguousarray(spvals, dtype=np.float64),
                              float(a_dec), int(maxpksperframe))
    # same element types as the Python code: (int, numpy intp)
    return list(zip(cols.tolist(), bins.astype(np.intp)))


def landmarks(pklist, mindt, targetdt, targetdf, maxpairsperpeak):
    """ Same landmarks as Analyzer.peaks2landmarks(), as an int64 array
        (one row per landmark), or None when the compiled code can't be used. """
    if not (AVAILABLE and _is_int(mindt) and mindt >= 0 and _is_int(targetdt)
            and _is_int(maxpairsperpeak)
            and isinstance(targetdf, (int, float, np.integer, np.floating))):
        return None
    if len(pklist) == 0:
        return np.zeros((0, 4), np.int64)
    try:
        peaks = np.asarray(pklist)
    except (ValueError, TypeError):
        return None
    if (peaks.ndim != 2 or peaks.shape[1] != 2
            or not np.issubdtype(peaks.dtype, np.integer)):
        return None
    cols = np.ascontiguousarray(peaks[:, 0], dtype=np.int64)
    bins = np.ascontiguousarray(peaks[:, 1], dtype=np.int64)
    if cols[0] < 0 or np.any(cols[1:] < cols[:-1]):
        return None
    return _landmarks(cols, bins, int(mindt), int(targetdt), float(targetdf),
                      int(maxpairsperpeak))


def _int_array(x):
    return (isinstance(x, np.ndarray) and np.issubdtype(x.dtype, np.integer)
            and x.dtype != np.uint64)


def store_hashes(ht, timehashpairs, idval, hashmask, timemask):
    """ The loop of HashTable.store() for the hashes whose bucket has room.
        Returns the others, in order, as [hash, count, val] lists for the
        random replacement, or None when the compiled code can't be used. """
    table = ht.table
    counts = ht.counts
    depth = ht.depth
    if not (AVAILABLE and isinstance(table, np.ndarray) and table.ndim == 2
            and table.dtype == np.uint32 and _int_array(counts)
            and counts.ndim == 1 and counts.shape[0] == table.shape[0]
            and 0 <= hashmask < table.shape[0]
            and _is_int(depth) and 0 <= depth <= table.shape[1]
            and _is_int(idval) and _is_int(timemask)
            and 0 <= idval and 0 <= timemask and idval + timemask < (1 << 31)):
        return None
    try:
        pairs = np.asarray(timehashpairs)
    except (ValueError, TypeError):
        return None
    if pairs.ndim == 1 and pairs.size == 0:
        return []
    if not (_int_array(pairs) and pairs.ndim == 2 and pairs.shape[1] == 2):
        return None
    times = np.ascontiguousarray(pairs[:, 0], dtype=np.int64)
    hashes = np.ascontiguousarray(pairs[:, 1], dtype=np.int64)
    full = np.empty((len(hashes), 3), np.int64)
    nfull = _store(table, counts, int(depth), int(hashmask), int(timemask),
                   int(idval), times, hashes, full)
    return full[:nfull].tolist()


def merge_tables(ht_into, ht, idoffset):
    """ The loop of HashTable.merge() for the buckets that keep all their
        values. Returns the other buckets (ascending, for the random
        subselection), or None when the compiled code can't be used. """
    table = ht_into.table
    counts = ht_into.counts
    httable = ht.table
    htcounts = ht.counts
    if not (AVAILABLE and isinstance(table, np.ndarray) and isinstance(httable, np.ndarray)
            and table.ndim == 2 and httable.ndim == 2
            and table.dtype == np.uint32 and httable.dtype == np.uint32
            and _int_array(counts) and _int_array(htcounts)
            and counts.ndim == 1 and htcounts.ndim == 1
            and _is_int(ht_into.depth) and ht_into.depth == table.shape[1]
            and htcounts.shape[0] <= min(table.shape[0], counts.shape[0], httable.shape[0])
            and _is_int(idoffset) and 0 <= idoffset < (1 << 32)):
        return None
    if (counts.size and counts.min() < 0) or (htcounts.size and htcounts.min() < 0):
        return None
    full = np.empty(htcounts.shape[0], np.intp)
    nfull = _merge(table, counts, int(ht_into.depth), httable, htcounts,
                   int(idoffset), full)
    return full[:nfull]


def warm_up():
    """ Compile the fingerprinting code now (or load it from numba's cache),
        before worker processes start: they then find it ready instead of
        each compiling it. """
    if not AVAILABLE:
        return
    prune_peaks(np.zeros((2, 3)), np.zeros(2), np.zeros(2), np.zeros(5), 0.5, 1)
    landmarks([(0, 0), (2, 0)], 2, 63, 31, 3)
    _store(np.zeros((2, 1), np.uint32), np.zeros(2, np.int32), 1, 1, 1, 2,
           np.zeros(1, np.int64), np.zeros(1, np.int64), np.zeros((1, 3), np.int64))

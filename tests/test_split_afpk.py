"""Test of the automatic cutting of long .afpk files (no audio needed).

   A one-hour peak file is added to a standard 14-bit database: it must be
   cut into equal segments under the 380.4 s limit, each recorded in the
   database, and a query anywhere in the hour must come out at its time in
   the whole file.  The database must keep the fields of the original
   HashTable, so that any audfprint reads it.
   Run: python tests/test_split_afpk.py"""
import gzip
import os
import pickle
import re
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np

import audfprint_analyze
import audfprint_match
import hash_table

HOP = 256 / 11025.0
tmp = tempfile.mkdtemp()
rng = np.random.default_rng(1)


def peak_file(name, seconds):
    """ A .afpk of random peaks, about 24 per second, sorted by time. """
    nframes = int(seconds / HOP)
    times = np.sort(rng.integers(0, nframes, int(seconds * 24)))
    peaks = np.c_[times, rng.integers(5, 250, len(times))]
    fn = os.path.join(tmp, name)
    audfprint_analyze.peaks_save(fn, peaks)
    return fn, peaks


def query_file(peaks, start_s, seconds=20):
    f0 = int(round(start_s / HOP))
    q = peaks[(peaks[:, 0] >= f0) & (peaks[:, 0] < f0 + int(seconds / HOP))].copy()
    q[:, 0] -= f0
    fn = os.path.join(tmp, "q_%d.afpk" % start_s)
    audfprint_analyze.peaks_save(fn, q)
    return fn, f0 * HOP


analyzer = audfprint_analyze.Analyzer()
long_fn, long_peaks = peak_file("radio.afpk", 3600)
short_fn, _ = peak_file("short.afpk", 200)
ht = hash_table.HashTable(hashbits=20, depth=100, maxtime=1 << 14)
ht.params['samplerate'] = 11025
analyzer.ingest(ht, long_fn)
assert analyzer.soundfilesegments == 10, analyzer.soundfilesegments
analyzer.ingest(ht, short_fn)
assert analyzer.soundfilesegments == 1

# 1. Equal segments under the limit, named <file> [00h00m00s - 00h06m09s].afpk
segments = [n for n in ht.names if n != short_fn]
assert len(segments) == 10 and short_fn in ht.names
pattern = re.compile(re.escape(long_fn[:-5]) + r" \[\d\dh\d\dm\d\ds - \d\dh\d\dm\d\ds\]\.afpk$")
assert all(pattern.match(n) for n in segments), segments[:2]
for name in segments:
    times = ht.retrieve(name)[:, 0]
    assert times.min() >= 0 and times.max() < 1 << 14
    assert ht.segment_of(ht.names.index(name))[0] == long_fn
assert ht.segment_of(ht.names.index(short_fn)) is None
print("ok 1: 10 equal segments under the limit, each recorded")

# 2. Queries anywhere in the hour (also across the cuts) -> time in the file
matcher = audfprint_match.Matcher()
for start_s in (5, 355, 368, 1390, 2000, 3575):
    qfn, true_s = query_file(long_peaks, start_s)
    matcher.results = audfprint_match.MatcherResults()
    matcher.file_match_to_msgs(analyzer, ht, qfn, dbasename="db.pklz")
    best = max(matcher.results.results.values(), key=lambda r: r.hashcommon)
    assert best.match == long_fn, best.match
    assert abs(best.timecode - true_s) < 0.02, (start_s, best.timecode)
print("ok 2: queries come out at their time in the whole file")

# 3. Adding the same file again is refused (its segments are there)
n = len(ht.names)
analyzer.ingest(ht, long_fn)
assert len(ht.names) == n and analyzer.soundfilesegments == 0
print("ok 3: the same file is not added twice")

# 4. Another track that takes a segment's name (and even its number of
#    hashes) is not taken for the segment
name = segments[3]
id_ = ht.names.index(name)
saved = ht.table.copy(), ht.counts.copy()
ht.table[ht.table >> np.uint32(14) == id_ + 1] = 0       # its hashes are gone
assert ht.segment_of(id_) is None
ht.table, ht.counts = saved
assert ht.segment_of(id_) is not None
print("ok 4: a track is only taken for a segment if it holds its hashes")

# 5. Files with exactly the attributes of the original HashTable
fn = os.path.join(tmp, "db.pklz")
ht.save(fn)


class _Plain(object):
    """ HashTable as any audfprint version sees it """


class _Raw(pickle.Unpickler):
    def find_class(self, module, name):
        if name == "HashTable":
            return _Plain
        return pickle.Unpickler.find_class(self, module, name)


with gzip.open(fn, "rb") as f:
    state = _Raw(f).load().__dict__
assert sorted(state) == ['counts', 'depth', 'dirty', 'hashbits', 'hashesperid',
                         'ht_version', 'maxtimebits', 'names', 'params', 'table']
assert state['maxtimebits'] == 14 and 'afpk_segments' in state['params']
print("ok 5: standard 14-bit database, the record lives in params")

# 6. Without cutting, the file is stored whole, as before
analyzer.split_afpk = False
ht2 = hash_table.HashTable(hashbits=20, depth=100, maxtime=1 << 14)
analyzer.ingest(ht2, long_fn)
assert ht2.names == [long_fn]
print("ok 6: --no-split-afpk stores the file whole")
print("ALL OK")

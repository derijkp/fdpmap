# fdpmap: exhaustive Smith-Waterman local aligner (no seeds)

Aligns DNA queries (FASTA/FASTQ, gz OK) against a reference FASTA and reports **every
non-intersecting local alignment with score ≥ `-s`**, on both strands. A query can have
many hits, and one reference locus can be hit by several parts of a query. Output is
SAM (default) or PAF, with CIGARs.

There are no seeds, k-mers, minimizers, chaining or X-drop anywhere. Every query base is
scored against every reference base.

## Build
    make            # needs g++ with AVX2 (-march=native) and zlib

## Usage
    fdpmap [options] ref.fa query.fq.gz > out.sam
    fdpmap -f paf -t 16 -s 60 ref.fa query.fa > out.paf

| option | default | meaning |
|---|---|---|
| `-A/-B` | 2 / 3 | match score / mismatch penalty |
| `-O/-E` | 5 / 2 | gap open / extend (a gap of length k costs O + k·E) |
| `-n` | 1 | penalty for N / IUPAC bases |
| `-s` | 40 | minimum alignment score reported |
| `-f` | sam | `sam` or `paf` |
| `-N` | 0 | maximum number of hits per query (0 = no limit) |
| `-t` | 1 | threads |
| `-m` | 2 | memory budget in GB for the exact traceback matrices (all threads together) |
| `--eqx` | | `=`/`X` instead of `M` |
| `--fwd-only` / `--rev-only` | | align only one query strand |
| `--no-filter` | | skip pass 1 and run exact W-E on the whole matrix (for testing only; very memory hungry) |

**Choose `-s` for your search space.** Chance local alignments scale with
log(query length × reference length). With the default scoring, a 1 kb query against a
human-sized genome gets random hits around the mid-40s. So use about 50–60 or higher
there. Smaller references can use lower values.

## How it works (and why it stays fully sensitive)

**Pass 1: lossless SIMD filter over the full DP matrix.** Striped Smith-Waterman
(Farrar) with affine gaps, using 32 × 8-bit saturating lanes in AVX2. It reports each
128-column reference block where some cell reaches `min(s, 8-bit ceiling)`. Saturation
can hide the true score after a long alignment, so a saturated block is padded on both
sides by the maximum reference span an alignment of score ≥ s can have for this query.
The padding is `m + (A·m − s − O)/E`.

Proof sketch: if a path never hits saturation, the computed score is never below the
true score. If it does hit saturation, the saturated cell lies on the alignment, so the
whole alignment is inside the padding. Either way, every alignment with score ≥ s lies
completely inside a reported region. The lazy-F loop also updates E, which is skipped in
some common implementations and can underestimate scores there. Reference chunks used for
threading overlap by the same span bound.

**Region shrinking (only for regions too big for `-m`).** Two exact int32 score-only scans
over the region use linear memory. A forward scan finds columns where alignments can end.
A scan on the reversed sequences finds columns where they can start. Each end is then
paired with the earliest feasible start, which gives the tightest region that is still
guaranteed to contain every alignment with score ≥ s.

**Pass 2: exact Waterman-Eggert.** Builds a full int32 H/E/F matrix over each region, then
repeats until the best score drops below s:
1. Take the best cell.
2. Trace back to get the CIGAR.
3. Forbid every cell on that path.
4. Recompute only the cells that change.

The result is the set of all non-intersecting local alignments (no shared aligned cell),
the classic definition used by lalign/SIM.

## Validation (in `test/`)
- **Filter vs no filter:** filtered output is byte-identical to `--no-filter` (exact W-E
  on the entire query × reference matrix). Tested on simulated data with implanted hits at
  0–30 % divergence with indels, on both strands, with dispersed repeats in the reference.
  Thresholds tested: 40, 300 and 600, so the 8-bit saturation path is exercised, along with
  the region-shrinking path.
- **Against an independent implementation:** results are identical to a naive Python W-E
  that recomputes the whole matrix after every hit (`test/naive.py`).
- **CIGARs:** every CIGAR was re-scored independently. AS, NM and the query length all
  match for 5,735 alignments (`test/cigcheck.py`).

## Speed
Pass 1 runs at about 17 billion cell updates/s per core (AVX2, 1 kb query). Measured on a
2-core machine:

| query vs 10 Mb reference, both strands, 2 threads | time |
|---|---|
| 150 bp | 0.19 s |
| 1 kb | 0.59 s |
| 5 kb (incl. full 5 kb hit traceback) | 3.7 s |

The time is linear in query length × reference length. Rough estimate for a 1 kb query
against a 3.1 Gb genome, both strands: about 6 core-minutes.

## Output details
- **Primary hit:** the best hit gets flag 0 or 16, keeps the full SEQ and uses soft clips.
- **Supplementary (2048):** a hit whose query interval overlaps every
  primary/supplementary hit by ≤ `--mask-level` (0.5). It is hard-clipped and keeps only the
  aligned SEQ.
- **Secondary (256):** every other hit. SEQ is `*`, MAPQ is 0.
- **MAPQ:** for primary/supplementary hits, MAPQ = 60·(1 − s2/s1). Here s2 is the best
  secondary hit that overlaps it on the query. This is a simple heuristic, not
  calibrated.
- **Tags:** `AS` (score), `NM` (edit distance), `tp:A:P/S`, `ql:i` (full original query length, also on hard-clipped and unmapped records). PAF has the minimap2-style
  12 columns plus `cg:Z:`.

## Limitations
- DNA only. Needs an x86 CPU with AVX2.
- The pass 2 matrix needs 13 bytes per cell. After region shrinking, this is roughly
  (query length) × (alignment ref span) × 13 bytes per hit cluster. For example, a single
  20 kb × 20 kb hit needs about 5 GB. If a region still does not fit in `-m`, fdpmap falls
  back to overlapping windows and **prints a warning**: alignments longer than the overlap
  may then be split. Raise `-m` to avoid this.
- Pass 2 is scalar. Queries with high-copy repeats (e.g. Alu or LINE content against the
  human genome) produce huge numbers of hits. Most of the time then goes into pass 2 and
  the output. `-N` caps the number of hits reported, not the scanning, which is always
  exhaustive.
- W-E semantics differ from minimap2's: tandem repeats yield several shifted,
  non-intersecting alignments rather than one chain.
- Lowercase (soft-masked) bases are aligned like any other bases.

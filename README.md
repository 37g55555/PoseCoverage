# PoseCoverage

Compare AMASS and BONES-SEED reference poses against a BVH collection. Each
reference pose is marked covered when its nearest BVH pose lies within its
same-clip-excluded k=4 reference radius. This is a geometric support test,
not a calibrated missing-motion percentage: matched cross-dataset poses have
not yet been verified.

## Layout

```text
PoseCoverage/
├── AMASS/                 # Raw AMASS subsets
├── BONES_SEED/            # Link to D:\bones-seed
├── BVH/                   # Raw BVH sessions and actor_heights.csv
└── datasets/
    ├── AMASS_preproc/     # Preprocessed AMASS poses
    ├── BONES_SEED_preproc/ # Preprocessed SOMA Uniform poses
    └── BVH_preproc/       # Preprocessed BVH poses
```

`body_models/smplh/` stores body models, `src/posecoverage/` stores the
pipeline code, and `processed/` holds generated indexes and comparisons.
Before running the full BVH batch, add one `path,height_m` row per session
to `BVH/actor_heights.csv`. A per-file row is also supported when needed:

```csv
path,height_m
261027-00-f-162-vicon-re-bvh,1.62
```

The preprocessing feature stores 21 yaw-aligned pelvis-relative joint
positions and pelvis height above an estimated floor, divided by normalization height
(64 values). For comparison, the code adds pelvis height to every joint's
vertical coordinate, including the pelvis. The resulting 22 ground-projected
joint positions are compared by RMS joint displacement in normalized-height units.
Horizontal root travel is excluded, so this measures framewise pose coverage.
Pelvis height is part of the nearest-neighbor distance: identical relative
postures at different jump heights still have a gap equal to their normalized
height difference. This preserves the airborne-versus-kneeling distinction;
interpret large gaps with both posture and height in mind.

The BVH parser handles the supplied Vicon rig and the BONES-SEED SOMA Uniform
rig separately. All three sources use a target of 60 fps without interpolation.
Each ours BVH uses its measured actor height. SOMA Uniform uses its shared rig's
neutral head-to-floor span (1.765749 m in the supplied base rig), not the
original performer's height. The batch CSV uses `path,height_m` with session paths relative
to `BVH`; nested BVH folders are allowed.

## Analysis

`build` stores AMASS and optional BONES-SEED poses in exact FAISS Flat
shards of at most one million frames to bound peak memory. On first use,
`compare` computes the k=4 radius for every reference pose, excluding its
entire source clip, using the NVIDIA GPU one index shard at a time. Radius
calculation resumes from completed shards if interrupted. `compare` then finds
the nearest BVH pose for every reference pose and records the per-pose covered
mask. The optional `--with-reverse` also searches BVH poses against the
reference shards.
On the first build, repeat `build --input` for every desired preprocessed
reference directory. Later, `--input` may name only a new or modified
preprocessed directory: indexed files are checked from the manifest, unchanged
files are reused, and new files are appended. If an indexed feature file
changes, the full index is rebuilt. Missing indexed files stop the build;
`build --force` replaces the index using only the directories supplied in that
command.

BONES-SEED preprocessing uses `soma_uniform/bvh` and the dataset metadata.
Mirrored files are excluded by default to avoid duplicating each recording;
`--include-mirrors` includes them when left/right variants are part of the
coverage question. The SOMA BVH's animated `Hips` position channels are used
in place of its bind-pose offset. The reference source remains visible in the
Plotly filter. In a small three-clip pilot, SOMA's normalized
thigh length was about 14% longer than sampled AMASS clips; these cross-rig
distances remain review scores rather than calibrated absence rates.

At 37.4 million reference frames, exact Flat vectors require about 9.3 GiB
on disk. Sharding keeps only one reference shard in GPU memory at a time.
BVH collections
above 50,000 frames use IVF-Flat: vectors retain float32 precision, while
the search visits selected index lists. No SQ8 quantization is used.

Before searching all reference frames, the program checks 32 poses from each
of up to 300 reference clips, balanced between AMASS and BONES-SEED. It
compares IVF with an exact Flat search and selects the fastest probe count
whose sampled GAP relative-error p99 is at most 0.5%, top-100 overlap is
at least 99/100, and nearest-ID recall is at least 99%. If no tested probe
count passes, it searches all IVF lists. The summary records both these
strict checks and the looser 1% GAP / 95-of-100 overlap checks. These are
sampled checks, not a guarantee for every frame.

On 4.84 million BVH poses and 9,600 poses from 150 AMASS plus 150 BONES-SEED
clips, using eight CPU threads:

| Search | Time | GAP relative error p99 | Top-100 overlap |
| --- | ---: | ---: | ---: |
| Exact Flat | 25.1 s | 0% | 100 |
| IVF-Flat, nprobe=16 | 2.6 s | 0.747% | 99 |
| IVF-Flat, nprobe=32 | 6.0 s | 0.0039% | 100 |
| IVF-Flat, nprobe=64 | 12.9 s | 0.0034% | 100 |

Probe 16 passes the looser criterion, while probe 32 is the fastest
setting that passes the strict criterion in this sample. Its maximum
single-frame relative error was 2.88%, so rare-frame GAP values still
deserve visual review. Full comparison time also includes index construction
and reading every reference clip. Reference radius construction is a separate
one-time step for each index version.

The comparison calculates reference-to-BVH local-radius coverage for every
reference frame at k=4. Full BVH-to-reference search and its directional
diagnostic are optional via `compare --with-reverse`. This follows the
bidirectional local-radius idea
of [WiCompass](https://sites.pitt.edu/~weigao/publications/mobicom26-wicompass.pdf#page=6),
with two important changes: this project uses joint coordinates instead of
learned VQ tokens, and the radius search excludes the query's **entire source
clip** so adjacent frames cannot define an artificially tiny radius. Here k
counts the kth neighbor **outside the entire source clip**. WiCompass counts
its query pose as the first neighbor (its k=2 radius reaches the first other
pose), so the same numeric k is not identical across the two implementations.
The resulting coverage fraction is a geometric diagnostic. It has no
confidence interval for correlated frames and does not account for cross-rig
bias; inspect uncovered poses before treating them as missing motions.

Prior pilot evidence (former 15-clip BVH collection):

These measurements informed defaults but have not been repeated on the new BVH collection.

- After actor-height scaling, sampled BVH thigh lengths were about 26–27%
  longer than AMASS thigh lengths; several shoulder and spine segments differed
  more. Height scaling alone therefore does not create a common skeleton.
- On 200 AMASS clips and 15 BVH clips, k=4 same-clip-inclusive local coverage
  was near zero across rigs. Excluding the query clip increased same-rig split
  controls from roughly 3–15% to 43–70%, showing that temporal neighbors were
  dominating the radius.
- Canonical bone lengths and a BVH session-wide floor did not remove the
  AMASS–BVH gap. A limb-direction representation helped some comparisons, but
  its semantic correctness cannot be tested without verified matching poses.
- For 40 AMASS jump clips and BVH `08`/`10`, the 99th-percentile projected
  pose change omitted by 60 fps versus 120 fps was 0.0124 and 0.0082
  actor-height-normalized joint RMS; 30 fps versus 60 fps was 0.0246 and
  0.0163, respectively. Thus 60 fps is a
  practical setting for these clips, not a universal optimum.


The floor is estimated as the clip's 1st percentile of its lowest joint
height. Moving to 0% or 5% changed typical root heights by less than 0.003
actor heights in sampled AMASS and BVH clips, but there is no measured floor
ground truth. Keep this as an explicit approximation, especially for elevated
or entirely airborne clips.

## First run in WSL

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda create -n posecoverage python=3.11 -y  # run once if the environment is absent
conda activate posecoverage
cd ~/PROJECT/PoseCoverage
python -m pip uninstall -y faiss-cpu  # remove an earlier CPU-only installation, if present
python -m pip install -r requirements.txt

python src/posecoverage/preprocessing/preprocess.py amass \
  --input AMASS --models body_models/smplh \
  --output datasets/AMASS_preproc --target-fps 60

python src/posecoverage/preprocessing/preprocess_bones_seed.py \
  --input BONES_SEED --output datasets/BONES_SEED_preproc \
  --target-fps 60

python src/posecoverage/preprocessing/preprocess.py bvh \
  --input BVH --heights-csv BVH/actor_heights.csv \
  --output datasets/BVH_preproc --target-fps 60

python src/posecoverage/knn_coverage/knn_coverage.py build \
  --input datasets/AMASS_preproc \
  --input datasets/BONES_SEED_preproc \
  --output processed/reference_index

# Compare all BVH poses with the reference and classify k=4 coverage.
# On the first run, this also computes the reference radii on the GPU.
# Append --with-reverse only if BVH-to-reference diagnostics are needed.
python src/posecoverage/knn_coverage/knn_coverage.py compare \
  --reference processed/reference_index \
  --ours datasets/BVH_preproc \
  --exclude-ours 00-tpose.npz \
  --output processed/coverage

python src/posecoverage/visualization/explore_coverage.py \
  --ours datasets/BVH_preproc --coverage processed/coverage --port 8050
# Open http://localhost:8050 in a browser; Ctrl+C stops the server.
```

`compare` computes missing reference radii once and reuses them on later
runs. It writes per-frame covered status, and the explorer groups uncovered
frames into intervals. `update` reuses the cached radii. Run `compare` when
the reference or a previously compared BVH file changes.

To index a new preprocessed reference directory later, only name that new
directory. Previously indexed AMASS and BONES-SEED features remain in the
manifest. Then run the full `compare` command again; it computes new radii:

```bash
python src/posecoverage/knn_coverage/knn_coverage.py build \
  --input datasets/NEW_REFERENCE_preproc \
  --output processed/reference_index
```

Any `00-tpose.bvh` calibration clips are preprocessed but omitted from
comparison by `--exclude-ours 00-tpose.npz`. The `--exclude-ours` option
can be repeated for other non-motion clips. To process one complete BVH
session with a single measured actor height:

```bash
python src/posecoverage/preprocessing/preprocess.py bvh \
  --input BVH/261027-00-f-162-vicon-re-bvh --height-m 1.62 \
  --output datasets/BVH_preproc/261027-00-f-162-vicon-re-bvh \
  --target-fps 60
```

With `--height-m`, `bvh` processes every BVH in that one session folder.
After preprocessing new sessions, use `update` to reuse the existing comparison.
Without `--add`, it finds all new BVH feature files under `--ours`:

```bash
python src/posecoverage/knn_coverage/knn_coverage.py update \
  --reference processed/reference_index \
  --ours datasets/BVH_preproc \
  --output processed/coverage

# Process only the new files in one selected session instead.
python src/posecoverage/knn_coverage/knn_coverage.py update \
  --reference processed/reference_index \
  --ours datasets/BVH_preproc \
  --add datasets/BVH_preproc/NEW_SESSION \
  --output processed/coverage
```

`update` retains old nearest distances unless new BVH poses are closer,
recalculates covered status using cached reference radii, and remaps BVH
frame IDs for the Plotly explorer. Already compared BVH files
are checked and skipped. With `--add`, other unprocessed sessions remain
pending. The first `compare` must finish before `update`; if the reference
or an existing BVH file changes, run `compare` again. `compare` always
recomputes the full BVH collection. If reverse analysis is needed after an
update, run `compare --with-reverse` to refresh it.

For a full BVH batch, add one measured height per session to
`actor_heights.csv` and rerun `bvh`; run `compare` for the initial collection.
Run `build` after preprocessing new reference files, then run `compare` to
recalculate radii and nearest distances against the updated reference. The preprocessing
commands also skip unchanged inputs.

## Outputs

- `reference_*.faiss` and `manifest.json` (in `processed/reference_index`): exact reference shards, frame mapping, and input signatures.
- `reference_radii.npy` and `reference_radii.json`: cached k=4 radii for every reference frame, tied to the current index manifest. Partial progress files are retained until completion.
- `distances.npz`: Reference frame distances, nearest BVH frame indices, and the per-frame k=4 covered mask.
- `summary.json`: reference distance distribution, full-frame k=4 geometric coverage,
  selected IVF probe count, sampled search-quality checks, and an explicit
  uncalibrated status. Reverse
  statistics appear only after `compare --with-reverse`.
  `analysis_status: primary_ready` means the primary results are saved but
  optional reverse analysis has not completed.
- `ours_manifest.json`: BVH frame order and input signatures used by `update`.
- `pose_map.npz`: generated 3D PCA display coordinates for the interactive explorer;
  automatically rebuilt when the reference inputs or displayed pose anchors change.

The explorer follows the searchable point map in FORM-HOI Explore the tasks.
It groups adjacent covered and uncovered reference frames within each clip and
shows one pose per interval. An uncovered point uses the frame with the largest
excess over its k=4 radius; a covered point uses the middle frame. The map has
no point-count limit. Point position and color describe the shown pose. BVH
poses are not map points; the nearest BVH pose can be overlaid in the skeleton
viewer. Search filenames, filter AMASS or BONES-SEED, and click a point to
inspect its interval. Previous/Next steps through uncovered intervals by peak
excess distance, followed by covered intervals. The 3D PCA map is for
exploration; comparison uses the full 66D representation. BONES-SEED category
and short description are stored in its feature metadata; the explorer
currently searches filenames.

Review candidate poses visually before interpreting them as missing motions.
A trustworthy semantic coverage percentage requires matched or human-reviewed
cross-dataset pose examples to test the rig correspondence.

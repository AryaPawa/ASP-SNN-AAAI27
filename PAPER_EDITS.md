# Paper Edits — items where the paper, not the code, should change

Per the implementation plan §0.2, where code and paper disagree the default is
to fix the code. This file lists the exceptions: places where the manuscript
text (not the code) is the thing that should change. **These are suggestions for
the authors to decide on; no `.tex`/`.pdf` is touched.** Maintained as the
implementation proceeds.

## 1. B.2 tanh vs. dot-product scorer

Supplementary B.2 states the trained scorer is the bilinear-tanh form
`q_{t,m} = w^T tanh(W_u b_{t-1} + W_g g_m)` and that "the tanh form ... is what
was trained everywhere in this paper". The code (T1) now implements this as the
default across all three point-cloud experiments, so this resolves **if** tanh
is indeed what trained. If the authors instead confirm the *dot-product* form
was what actually trained the bundled results, then B.2's sentence and the main
paper's `q_{t,m}` equation must be reversed to the scaled dot product. **The
authors must decide which is true; the code keeps both behind `score_form`.**

## 2. Main-paper Limitations/Conclusion vs. supplementary §J

The main text says the `W_u=0` scorer "is the most informative experiment
absent" and "Nor do we run a fixed-order control at matched capacity"; §J.3 and
§J.4 report both with three-seed numbers. Recommend updating the Limitations and
Conclusion to reflect that these experiments now exist.

## 3. §J.11 descriptor names (T2)

The Eq. (3) descriptor is `[centroid; per-axis variance; max radial extent;
||centroid||_2]`. The §J.11 leave-one-out lists the fourth component as
"distance-to-visited", which is not a component of Eq. (3) (`||x_bar_m||_2` is
the centroid's distance from the origin, not distance to visited chunks).
Reconcile the naming: the code implements Eq. (3) with the channel named
`centroid_norm`.

## 4. S3DIS crop size (T17)

Supp. H.3 builds the Beam argument on a 256-point / ~1.0 m crop; the shipped
headline `s3dis_seg.yaml` is 512-point / 2.0 m. Confirm which crop produced the
48.50 mIoU headline. The plan ships `s3dis_A3.yaml` at H.4's 1.0 m/256/4096 and
keeps the 2.0 m config as the named (unrun) falsification probe.

## 5. ShapeNetPart undisclosed components (T31)

`shapenet_seg.yaml` enables components absent from the paper: multiscale fine
encoder, boundary-aware head, soft-FPS, spiking seg head. Either describe them
in the supplement or disable them.

## 6. §D.4 "will accompany the released code"

AAAI-27 explicitly says such claims are not evidence of reproducibility. Either
ship the visitation traces (T25) or drop the sentence.

## 7. §J.12 vs. Table 1

The 5.5 M configuration reaches 91.96% — better than the 18.75 M headline of
90.62% — and reduces the SPM gap from 1.7 to 0.32. §J.12 already flags this and
says "the matched configuration is the one any revision would promote to the
headline." Recommend actually promoting it.

## 8. Typos

- "Supplementary supplementary Corollary S18" and "Supplementary supplementary
  Proposition S25" (duplicated word, twice).
- "so the label is unidentifiable; **A** falsifiable prediction follows" (stray
  capital after a semicolon).

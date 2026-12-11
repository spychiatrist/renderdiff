# FLIP sample pair (NVIDIA)

`reference.png` and `test.png` are the sample images from the NVIDIA FLIP repository,
https://github.com/NVlabs/flip (`images/reference.png` and `images/test.png` at commit
6540b7189770), distributed there under the BSD 3-Clause License in `LICENSE` next to this
file (copyright NVIDIA Corporation & Affiliates).

Modified: both are cropped to the central 960x540 pixels of the 1920x1080 originals
(x 480 to 1440, y 270 to 810). The pixels are otherwise unchanged; they are not resized,
because resizing would average away the per-pixel noise that makes this pair interesting.

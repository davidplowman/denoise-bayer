# AI Denoise training for RGB images

## Introduction

The code here should allow you to train Bayer image denoising models. The code, however, is merely what I typed in
to get my own use cases to work, and is therefore still a work in progress. It is provided only on the off chance
that it is useful to you.

## `patch_dataset.py`

This file creates and caches datasets of noisy/denoised images. Given a folder, it recurses and finds all
directories where there is a `noisy.dng` and `gt.dng` (ground truth) image. It also accepts the "noisy" and
"ground truth" image names used by the SIDD dataset - so that you can include the SIDD dataset in your
training.

I haven't got round to publishing any datasets yet.

## `nafnet.py` and `unet.py`

These are the model definitions. Not too much to say here.

## `run.py`

This is the code you'll want to run to do the training. You'll need to
update the variables pointing to the dataset root folder, and to a
"favourite" test image in there. Thereafter the `Trainer` class should
do most of what you need. Generally I found I had to leave the machine
doing many separate training runs as they all "land" slightly
differently - some good, some bad.

I was using an NVidia RTX 4080 Super. A single training run was taking an hour or two, so leaving `Trainer.train`
running overnight (or better, over the weekend) would normally give me some OK results.

## License

This software is distributed under a [BSD 2-Clause License](LICENSE).

As a courtesy, if it helps you to create useful denoise models for the Rasperry Pi, we would appreciate them
being shared with us and the wider community.
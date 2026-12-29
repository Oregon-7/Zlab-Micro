"""Train the original architecture on enhanced inputs, with v1's recipe and photo split."""

import sys

import circles
import train

from prep import enhance

train.preprocess = lambda image: circles.preprocess(enhance(image))
if __name__ == "__main__":
    sys.argv = [sys.argv[0], "--epochs", "100", "--pause", "0.05", "--out", "clean_unet", "--smoke"]
    train.main()

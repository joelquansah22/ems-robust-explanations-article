"""Picklable task functions for the parallel-runner tests."""
import time


def square(x):
    return {"x": x, "y": x * x}


def sleepy(seconds):
    time.sleep(seconds)
    return {"slept": seconds}

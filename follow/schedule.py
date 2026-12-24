"""Curriculum schedule shared by training and config validation."""


def plan(fit):
    return [
        (i, stage["depths"])
        for i, stage in enumerate(fit["stages"], 1)
        for _ in range(stage["rounds"])
    ]

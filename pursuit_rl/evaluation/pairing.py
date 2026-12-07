"""Match controller evaluations on the same seed and episode slot."""


def match_episode_rows(reference, candidate):
    left = {(row["seed"], row["slot"]): row for row in reference}
    right = {(row["seed"], row["slot"]): row for row in candidate}
    if len(left) != len(reference) or len(right) != len(candidate) or left.keys() != right.keys():
        raise ValueError("Evaluation methods must use identical, unique episode identifiers")
    return [(row, right[key]) for key, row in left.items()]

# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0


def identity(raw):
    """
    Extract model, dataset, DP epsilon, and ICL run identifiers from raw run config.

    Reads raw["config"], keeps the last path segment of the model and dataset names, converts an
    integer-valued epsilon to int, and returns epsilon as a string (or None). Sets icl to
    "icl_zero_shot" or "icl_<few_shot>_shot" when training epochs is 0, otherwise to None.
    """
    config = raw["config"]
    model = str(config["model"]["name"]).split("/")[-1]
    dataset = str(config["dataset"]["name"]).split("/")[-1]
    epsilon = config["dp"]["epsilon"]
    if epsilon is not None and float(epsilon) == int(epsilon):
        epsilon = int(epsilon)
    icl = None
    if config["training"]["epochs"] == 0:
        few_shot = config["generation"].get("few_shot")
        icl = "icl_zero_shot" if few_shot is None else f"icl_{few_shot}_shot"
    return {
        "model": model,
        "dataset": dataset,
        "epsilon": None if epsilon is None else str(epsilon),
        "icl": icl,
    }


def get(d, *keys):
    """
    Safely traverse a nested dictionary along a sequence of keys.

    Looks up each key in order and returns None as soon as an intermediate value is not a
    dictionary; a missing key also yields None.
    """
    for key in keys:
        if not isinstance(d, dict):
            return None
        d = d.get(key)
    return d


def eps_sort_key(eps):
    """
    Compute a sort key ordering ICL runs, then non-DP runs, then DP runs by descending epsilon.

    Maps values starting with 'icl' to rank 0, 'no_dp' to rank 1, numeric epsilons to rank 2
    (negated, so descending), and any other value to rank 3.
    """
    if str(eps).startswith("icl"):
        return (0, str(eps))
    if eps == "no_dp":
        return (1, 0.0)
    try:
        return (2, -float(eps))
    except (ValueError, TypeError):
        return (3, str(eps))

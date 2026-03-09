from drifting_features import Drift, DriftingFeature, AbruptDrift, GradualDrift, IncrementalDrift, Concept
import random

def no_overlapping(concept_pool, concept):
    """Return True if `concept` does NOT overlap any concept in `concept_pool`.

    Overlap is defined on the numeric interval [min_val, max_val].
    Touching at boundaries (e.g., new.max_val == old.min_val) is treated as non-overlapping.
    """

    if concept is None:
        raise ValueError("concept must not be None")

    # Best-effort attribute access (supports either min_val/max_val or min/max)
    new_min = getattr(concept, "min_val", getattr(concept, "min", None))
    new_max = getattr(concept, "max_val", getattr(concept, "max", None))
    if new_min is None or new_max is None:
        raise AttributeError("Concept must have min_val/max_val (or min/max).")

    new_min = float(new_min)
    new_max = float(new_max)
    if new_min > new_max:
        new_min, new_max = new_max, new_min

    for existing in concept_pool or []:
        old_min = getattr(existing, "min_val", getattr(existing, "min", None))
        old_max = getattr(existing, "max_val", getattr(existing, "max", None))
        if old_min is None or old_max is None:
            raise AttributeError("All concepts in concept_pool must have min_val/max_val (or min/max).")

        old_min = float(old_min)
        old_max = float(old_max)
        if old_min > old_max:
            old_min, old_max = old_max, old_min

        # Non-overlap if one interval is entirely to the left/right of the other.
        # Boundary-touching is allowed (<= / >=).
        if not (new_max <= old_min or new_min >= old_max):
            return False

    return True

def structure_stream(
        num_abrupt,
        num_gradual,
        num_incremental,
        num_recurrent,
        drifting_feature: DriftingFeature
):
    total_drift = num_abrupt + num_gradual + num_incremental
    num_of_chunks = 2 * total_drift + 1 - num_abrupt
    feature_range = drifting_feature.max_val - drifting_feature.min_val
    chunk_size = feature_range / num_of_chunks
    num_concepts = total_drift + 1 - num_recurrent

    concept_range = feature_range / (num_concepts * 2)

    concept_pool = []
    while len(concept_pool) < num_concepts:
        start_value = random.uniform(drifting_feature.min_val, drifting_feature.max_val - concept_range)
        end_value = start_value + concept_range
        con = Concept(feature_name=drifting_feature.name, min_val=start_value, max_val=end_value, average=(start_value + end_value) / 2, median=(start_value + end_value) / 2)
        if no_overlapping(concept_pool, con):
            concept_pool.append(con)

    random.shuffle(concept_pool)
    recurrent = concept_pool[:num_recurrent]


    random.shuffle(recurrent)
    concept_pool = concept_pool + recurrent

    # random.shuffle(concept_pool)
    # NOTE: store *instances* (not classes). Use comprehensions so each drift is a distinct object.
    drift_pool = (
        [AbruptDrift(feature_name=drifting_feature.name) for _ in range(num_abrupt)]
        + [GradualDrift(feature_name=drifting_feature.name, length=1) for _ in range(num_gradual)]
        + [IncrementalDrift(feature_name=drifting_feature.name, length=1) for _ in range(num_incremental)]
    )
    random.shuffle(drift_pool)

    if len(concept_pool) - len(drift_pool) != 1:
        raise ValueError("Number of concepts must be one more than number of drift types.")
    structured = []
    for i in range(len(drift_pool)):
        structured.append(concept_pool[i])
        structured.append(drift_pool[i])
    structured.append(concept_pool[-1])

    if len(structured) != ( num_abrupt + num_gradual + num_incremental ) * 2 + 1:
        raise ValueError("Structured number of concepts does not match number of drifts.")

    return structured







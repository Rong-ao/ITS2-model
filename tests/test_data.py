from its2_model.preprocessing import normalize_sequence, split_records, SequenceRecord


def test_normalize_sequence_handles_ambiguous_bases():
    assert normalize_sequence("acgtu-") == "ACGTNN"


def test_split_records_keeps_species_in_train():
    records = [
        SequenceRecord(sequence="AAAA", species="sp1"),
        SequenceRecord(sequence="AAAT", species="sp1"),
        SequenceRecord(sequence="CCCC", species="sp2"),
        SequenceRecord(sequence="CCCT", species="sp2"),
    ]
    train, val, test = split_records(records, train_ratio=0.5, val_ratio=0.25, seed=1)
    train_species = {r.species for r in train}
    assert "sp1" in train_species and "sp2" in train_species
    assert len(train) + len(val) + len(test) == len(records)

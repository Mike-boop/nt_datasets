from cnsp_datasets.annotate.chunking import utterances


def _seg(words):
    return {"start": words[0][0], "end": words[-1][1], "text": " ".join(w for _, _, w in words),
            "words": [{"word": w, "start": a, "end": b} for a, b, w in words]}


def test_padding_and_clipping():
    u = utterances([_seg([(0.05, 0.4, "a"), (0.5, 1.0, "b")]), _seg([(5.0, 5.9, "c")])], duration=6.0)
    assert [(x.start, x.end, x.text) for x in u] == [(0.0, 1.15, "a b"), (4.85, 6.0, "c")]


def test_close_neighbours_meet_halfway():
    u = utterances([_seg([(0.0, 1.0, "a")]), _seg([(1.1, 2.0, "b")])], duration=3.0)
    assert u[0].end == u[1].start == 1.05


def test_overlapping_segments_do_not_overlap():
    a = {"start": 0.0, "end": 2.0, "text": "a", "words": []}
    b = {"start": 1.5, "end": 3.0, "text": "b", "words": []}
    u = utterances([b, a], duration=4.0)  # unsorted input, no word timings: segments kept whole
    assert [x.text for x in u] == ["a", "b"] and u[0].end == u[1].start == 1.75


def test_long_segment_split_at_largest_pause():
    words = [(t, t + 0.4, f"w{i}") for i, t in enumerate([0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13, 14, 15])]
    u = utterances([_seg(words)], duration=20.0, max_duration=10.0)
    assert len(u) == 2
    assert u[0].text.split()[-1] == "w5" and u[1].text.split()[0] == "w6"  # the 2.6 s pause
    assert u[0].end <= u[1].start


def test_split_respects_min_duration():
    words = [(0.0, 0.2, "a"), (5.0, 15.0, "b"), (15.1, 25.0, "c")]
    u = utterances([_seg(words)], duration=30.0, max_duration=10.0, min_duration=1.0)
    # the 4.8 s pause would leave a 0.2 s piece: split at the other pause instead
    assert [x.text for x in u] == ["a b", "c"]


def test_untimed_words_join_neighbours():
    seg = {"start": 0.0, "end": 2.0, "text": "% 3 a b",
           "words": [{"word": "%"}, {"word": "a", "start": 0.5, "end": 0.8}, {"word": "3"},
                     {"word": "b", "start": 1.0, "end": 1.5}]}
    u = utterances([seg], duration=2.0)
    assert u[0].text == "% a 3 b" and u[0].start == 0.35


def test_empty_segments_dropped():
    assert utterances([{"start": 0.0, "end": 1.0, "text": " ", "words": []}], duration=1.0) == []

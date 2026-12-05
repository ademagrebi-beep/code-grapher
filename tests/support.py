"""Shared assertions. ``assert_partition`` encodes the chunker's core invariants."""
import _bootstrap  # noqa: F401

from code_indexer.parser import split_lines


def assert_partition(tc, source, file_index):
    """Every non-blank line is in exactly one chunk; text/ranges are exact; links are consistent."""
    lines = split_lines(source)
    chunks = file_index.chunks
    covered = []
    prev_end = 0
    ids = set()
    for c in chunks:
        tc.assertNotIn(c.id, ids, "duplicate chunk id")
        ids.add(c.id)
        tc.assertGreater(c.start_line, prev_end, f"{c.id} overlaps or is out of order")
        tc.assertGreaterEqual(c.end_line, c.start_line)
        tc.assertEqual(c.text, "".join(lines[c.start_line - 1:c.end_line]), f"{c.id} text != source slice")
        tc.assertTrue(lines[c.start_line - 1].strip(), f"{c.id} starts on a blank line")
        tc.assertTrue(lines[c.end_line - 1].strip(), f"{c.id} ends on a blank line")
        covered.extend(range(c.start_line, c.end_line + 1))
        prev_end = c.end_line
    nonblank = [i for i, ln in enumerate(lines, 1) if ln.strip()]
    tc.assertEqual([i for i in covered if lines[i - 1].strip()], nonblank, "non-blank lines lost or duplicated")
    by_id = {c.id: c for c in chunks}
    for c in chunks:
        if c.parent_id is not None:
            tc.assertIn(c.id, by_id[c.parent_id].child_ids)
        for child in c.child_ids:
            tc.assertEqual(by_id[child].parent_id, c.id)
    tc.assertEqual(file_index.module.chunk_ids, [c.id for c in chunks])

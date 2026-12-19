"""Synthetic regression cases. Run from this directory or use unittest discovery."""
import unittest
from fractions import Fraction as F
from gate_audit import audit, interval


class GateAuditTests(unittest.TestCase):
    def test_priority_at_an_interior_tie(self):
        m, d = (2, 3, 1), (2, 1, 3)
        self.assertEqual(interval(m, d, 0), (F(1, 2), F(1, 2), True, True))
        self.assertIsNone(interval((3, 2, 1), (1, 2, 3), 1))

    def test_distinct_winners_no_feasible_solution(self):
        self.assertIsNone(interval((1, 3, 0), (1, 0, 3), 0))

    def test_interior_only_and_constant_tie(self):
        self.assertEqual(interval((3, 2, 0), (0, 2, 3), 1),
                         (F(1, 3), F(2, 3), False, True))
        self.assertIsNone(interval((1, 1), (1, 1), 1))

    def test_partial_not_exact(self):
        rows = [dict(true="G", pred="T", mapped="T", direct="T",
                     v_Ti=v, v_Met=".8") for v in (".5", ".51")]
        answer = audit(rows)
        self.assertEqual(answer["certified_errors"], 1)
        self.assertEqual(answer["unresolved_errors"], 1)
        self.assertNotIn("oracle_hits", answer)

    def test_role_switch_without_membership_change(self):
        x = dict(true="G", pred="Ti", reference="G", eta="1", gate="0",
                 m_T=".4", m_Ti=".35", m_G=".2", m_Met=".05",
                 d_T=".4", d_Ti=".05", d_G=".5", d_Met=".05")
        r = audit([x])
        self.assertEqual((r["introduced"], r["recoverable"], r["membership_change"]),
                         (1, 1, 0))
        with self.assertRaises(ValueError):
            audit([dict(x, pred="T")])

    def test_bad_shares_and_missing_input(self):
        with self.assertRaises(ValueError):
            audit([])
        with self.assertRaises(ValueError):
            audit([dict(true="G", pred="Ti", mapped="G", direct="G",
                        v_Ti=".3", v_Met=".8")])


if __name__ == "__main__":
    unittest.main()

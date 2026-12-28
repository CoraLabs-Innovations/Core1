import unittest

from core1 import memory_world as world


class MemoryWorldTest(unittest.TestCase):
    def test_edits_rebuild_the_true_record(self):
        for at, pack in enumerate(world.PACKS):
            told = world.history(pack, 150, 40 + at, unseen=0.3)
            record = told['start']
            for event in told['events']:
                self.assertTrue(world.same_record(record, event['before']))
                record, bad = world.apply_edit(record, event['edit'])
                self.assertFalse(bad)
                self.assertEqual(world.read_values(record), event['answers'])

    def test_kinds_that_change_nothing_change_nothing(self):
        for event in world.history(world.PACKS[0], 300, 7, nothing=1.0)['events']:
            self.assertEqual(event['edit'], 'no change')

    def test_program_carries_out_operations(self):
        record = 'van: Dana | before: Ada\nmap: Dana | before: Tom\nlunch: Mon 10:00 | before: -\ncups: 4 | before: 9\nkept together: van + map'
        lent = world.run_operation(record, {'op': 'loan', 'thing': 'the van', 'to': 'Mia', 'until_back': 'Tom'})
        self.assertIn('map: Mia | before: Dana | until Tom is back, then Dana', lent)
        back = world.run_operation(lent, {'op': 'back', 'person': 'Tom'})
        self.assertIn('van: Dana | before: Mia\nmap: Dana | before: Mia', back)
        self.assertIn('lunch: Tue 09:00', world.run_operation(record, {'op': 'shift', 'thing': 'lunch', 'days': 1, 'hours': -1}))
        self.assertIn('cups: 9 | before: 4', world.run_operation(record, {'op': 'undo', 'thing': 'cups'}))
        with self.assertRaises(KeyError):
            world.run_operation(record, {'op': 'give', 'thing': 'boat', 'to': 'Mia'})


if __name__ == '__main__':
    unittest.main()

import copy
import random
import unittest

from core1 import changing_world as world

PACK = {'setting': 'a small boat yard', 'people': ['Ada', 'Bao', 'Chidi', 'Dana', 'Emil', 'Fatou', 'Goro', 'Hana'],
        'items': ['van key', 'red lamp', 'sail bag', 'tool chest', 'logbook'], 'meetings': ['launch talk', 'paint review', 'crew lunch'],
        'stocks': ['ropes', 'buoys', 'brushes'], 'duties': ['gate watch', 'fuel ordering', 'deck cleaning'], 'groups': ['night crew', 'safety panel'],
        'other_team': 'the harbour school'}


class ChangingWorldTest(unittest.TestCase):
    def test_edits_and_operations_agree_with_the_truth(self):
        for seed in range(8):
            told = world.history(PACK, 200, seed, extra=0.4, unseen=0.2, hurt=0.3, lasting=seed % 2 == 0)
            now = world.State.read(told['start'], told['slots'])
            for event in told['events']:
                self.assertEqual(now.text(), event['before'])
                after, bad = world.edited(now, event['edit'])
                self.assertFalse(bad)
                run = copy.deepcopy(now)
                self.assertFalse(run.run(event['ops']))
                self.assertTrue(world.same(run, after))
                self.assertEqual(after.answers(), event['answers'])
                now = after

    def test_a_mention_repairs_a_wrong_record(self):
        told = world.history(PACK, 400, 3, hurt=1.0)
        fixed = [e for e in told['events'] if e['kind'] == 'confirm' and e.get('hurt', {}).get('edit', 'no change') != 'no change']
        self.assertGreater(len(fixed), 5)
        for event in fixed:
            state = world.State.read(event['hurt']['before'], told['slots'])
            after, _ = world.edited(state, event['hurt']['edit'])
            name = event['named'][0]
            self.assertEqual(after.answers()[name], event['answers'][name])

    def test_replies_are_read_generously(self):
        kind = {'the bar': 'duty', 'van': 'item', 'lunch': 'meeting', 'cups': 'stock'}
        state = world.State.read('the bar: Ada | before: -\nvan: Bo | before: -\nlunch: Mon 10:00 | before: -\ncups: 4 | before: -', kind)
        for reply in ('bar: Lena | before: Ada', '**The bar**: Lena | before Ada', '1. the bar:Lena|before: Ada.', 'Changed lines: `the bar: Lena | before: Ada`'):
            after, bad = world.edited(state, reply)
            self.assertFalse(bad, reply)
            self.assertEqual((after.now['the bar'], after.before['the bar']), ('Lena', 'Ada'))
        self.assertEqual(world.edited(state, 'lunch: Tuesday 9:00 | before: Mon 10:00')[0].answers()['lunch'], 'Tue 09:00')
        self.assertTrue(world.edited(state, 'boat: Lena')[1])

    def test_two_operations_read_the_record_before_the_message(self):
        state = world.State.read('van: Ada | before: -\nlamp: Bo | before: -', {'van': 'item', 'lamp': 'item'})
        state.run('all items Ada -> Bo\nall items Bo -> Ada')
        self.assertEqual(state.answers(), {'van': 'Bo', 'lamp': 'Ada'})

    def test_damage_changes_the_record(self):
        w = world.World(PACK, random.Random(0))
        self.assertNotEqual(world.damaged(w, random.Random(1), []).text(), w.text())

    def test_a_value_of_another_kind_is_refused(self):
        state = world.State.read('van: Ada | before: -\nlunch: Mon 10:00 | before: -', {'van': 'item', 'lunch': 'meeting'}); old = state.text()
        self.assertEqual(len(state.run('set lunch = van')), 1); self.assertEqual(len(state.run('set van = lunch')), 1); self.assertEqual(state.text(), old)


if __name__ == '__main__':
    unittest.main()

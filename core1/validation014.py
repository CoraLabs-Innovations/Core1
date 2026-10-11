"""Frozen synthetic transfer pilot; no model-based selection or human-review claim."""
from fractions import Fraction as F
from itertools import product, combinations
from .data import validate


def cases():
    rows = []
    def add(family, prompt, successes, total, check):
        answer = F(successes, total)
        if answer != check:
            raise ValueError('Independent oracle mismatch')
        rows.append(dict(id=f'v014-{family}-{1+sum(r["family"]==family for r in rows)}',
            family=family, split='validation', prompt=prompt+' Answer an exact fraction.',
            expected=str(answer), answer_kind='fraction', source='original finite-space enumeration',
            generator_revision='validation014-v1', verification='enumeration checked against closed-form oracle',
            review_status='programmatically_checked; human_review_pending',
            usage_rights='original Cora Labs examples; release license undecided'))
    for red, blue, draw, wanted, check in [(3,4,3,2,F(12,35)),(4,3,2,1,F(4,7))]:
        outcomes=list(combinations(range(red+blue),draw))
        add('urn_without_replacement',f'A bag contains {red} red and {blue} blue balls. Draw {draw} balls uniformly without replacement. What is the probability of exactly {wanted} red balls?',sum(sum(x<red for x in s)==wanted for s in outcomes),len(outcomes),check)
    for sides, throws, target, check in [(4,3,2,F(9,64)),(6,2,5,F(5,36))]:
        outcomes=list(product(range(1,sides+1),repeat=throws))
        add('first_hit',f'An independent fair {sides}-sided die labeled 1 through {sides} is rolled {throws} times. What is the probability that the first appearance of {target} is on the final roll?',sum(all(x!=target for x in s[:-1]) and s[-1]==target for s in outcomes),len(outcomes),check)
    for steps, cutoff, check in [(4,2,F(5,16)),(5,1,F(1,2))]:
        outcomes=list(product((-1,1),repeat=steps))
        add('random_walk_endpoint',f'A walker starts at 0 and takes {steps} independent steps. Each step moves +1 or -1 with equal probability. What is the probability the final position is at least {cutoff}?',sum(sum(s)>=cutoff for s in outcomes),len(outcomes),check)
    for n, minimum, exact, check in [(4,1,2,F(2,5)),(5,2,3,F(5,13))]:
        outcomes=[s for s in product((0,1),repeat=n) if sum(s)>=minimum]
        add('conditioned_coin_count',f'{n} independent fair coins are tossed. Given that at least {minimum} show heads, what is the probability exactly {exact} show heads?',sum(sum(s)==exact for s in outcomes),len(outcomes),check)
    for sides, threshold, check in [(4,5,F(1,2)),(6,8,F(2,9))]:
        outcomes=[s for s in product(range(1,sides+1),repeat=2) if sum(s)%2==0]
        add('conditioned_dice_sum',f'Two independent fair {sides}-sided dice, each labeled 1 through {sides}, are rolled. Given their sum is even, what is the probability their sum is greater than {threshold}?',sum(sum(s)>threshold for s in outcomes),len(outcomes),check)
    for n, minimum, check in [(3,2,F(20,27)),(4,3,F(16,27))]:
        outcomes=list(product(range(3),repeat=n))
        add('redundant_components',f'A system has {n} independent components, each working with probability 2/3. The system operates if at least {minimum} components work. What is the probability the system operates?',sum(sum(x<2 for x in s)>=minimum for s in outcomes),len(outcomes),check)
    validate(rows)
    return rows

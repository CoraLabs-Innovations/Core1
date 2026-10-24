# Experiment 019 audit sample

Bank `data/generated/probability-019.jsonl` sha256 `e48ba6a892fc38bbff3d47018736ed1ddae8203c6d7a5870ee8210f1448b1b6b`  
Generator `core1/probability_bank.py` sha256 `df026c6a84a0867128e66d38df790ca246e04382f741271a18f6f97d6b675336`

Read the generator source and these 28 records, then record your decision with `python -m core1.probability_bank review`. This file is a reading aid only; it is not an approval.

## 1. probability-019-train-count_ratio-007
*train · count_ratio · wording 0 · irreducible*

A bag holds 7 striped socks and 19 plain socks. One item is drawn uniformly at random. What is the probability that it is one of the striped socks? Answer an exact fraction.

- Explanation: The total is 7+19=26 equally likely outcomes and 7 are favorable, so the probability is 7/26.
- Answer: `7/26`

## 2. probability-019-train-count_ratio-097
*train · count_ratio · wording 0 · reducible*

A bag holds 2 glass beads and 26 wooden beads. One item is drawn uniformly at random. What is the probability that it is one of the glass beads? Answer an exact fraction.

- Explanation: The total is 2+26=28 equally likely outcomes and 2 are favorable, so the probability is 2/28=1/14.
- Answer: `1/14`

## 3. probability-019-train-count_ratio-020
*train · count_ratio · wording 1 · irreducible*

Among 36 equally likely raffle tickets, exactly 17 are winning. One is chosen uniformly. What is the probability that it is winning? Answer an exact fraction.

- Explanation: There are 36 equally likely outcomes and 17 are favorable, so the probability is 17/36.
- Answer: `17/36`

## 4. probability-019-train-count_ratio-098
*train · count_ratio · wording 1 · reducible*

Among 28 equally likely files, exactly 26 are encrypted. One is chosen uniformly. What is the probability that it is encrypted? Answer an exact fraction.

- Explanation: There are 28 equally likely outcomes and 26 are favorable, so the probability is 26/28=13/14.
- Answer: `13/14`

## 5. probability-019-train-count_ratio-045
*train · count_ratio · wording 2 · irreducible*

A box contains 10 plain socks and 21 striped socks. Pick one item uniformly. Find the probability of picking one of the striped socks. Answer an exact fraction.

- Explanation: The total is 21+10=31 equally likely outcomes and 21 are favorable, so the probability is 21/31.
- Answer: `21/31`

## 6. probability-019-train-count_ratio-075
*train · count_ratio · wording 2 · reducible*

A box contains 15 plain socks and 20 striped socks. Pick one item uniformly. Find the probability of picking one of the striped socks. Answer an exact fraction.

- Explanation: The total is 20+15=35 equally likely outcomes and 20 are favorable, so the probability is 20/35=4/7.
- Answer: `4/7`

## 7. probability-019-train-count_ratio-070
*train · count_ratio · wording 3 · irreducible*

9 of 13 equally likely survey forms are complete. If one is selected at random, what is the chance it is complete? Answer an exact fraction.

- Explanation: There are 13 equally likely outcomes and 9 are favorable, so the probability is 9/13.
- Answer: `9/13`

## 8. probability-019-train-count_ratio-100
*train · count_ratio · wording 3 · reducible*

15 of 24 equally likely raffle tickets are winning. If one is selected at random, what is the chance it is winning? Answer an exact fraction.

- Explanation: There are 24 equally likely outcomes and 15 are favorable, so the probability is 15/24=5/8.
- Answer: `5/8`

## 9. probability-019-train-count_ratio-059
*train · count_ratio · wording 4 · irreducible*

There are 6 glass beads and 11 wooden beads in a jar, all equally likely to be drawn. What is P(drawing one of the glass beads)? Answer an exact fraction.

- Explanation: The total is 6+11=17 equally likely outcomes and 6 are favorable, so the probability is 6/17.
- Answer: `6/17`

## 10. probability-019-train-count_ratio-113
*train · count_ratio · wording 4 · reducible*

There are 10 winning tickets and 18 blank tickets in a jar, all equally likely to be drawn. What is P(drawing one of the winning tickets)? Answer an exact fraction.

- Explanation: The total is 10+18=28 equally likely outcomes and 10 are favorable, so the probability is 10/28=5/14.
- Answer: `5/14`

## 11. probability-019-train-count_ratio-036
*train · count_ratio · wording 5 · irreducible*

A random draw selects one of 31 seeds with equal probability. 14 of them are sprouted. What is the probability that the draw is sprouted? Answer an exact fraction.

- Explanation: There are 31 equally likely outcomes and 14 are favorable, so the probability is 14/31.
- Answer: `14/31`

## 12. probability-019-train-count_ratio-114
*train · count_ratio · wording 5 · reducible*

A random draw selects one of 42 files with equal probability. 27 of them are encrypted. What is the probability that the draw is encrypted? Answer an exact fraction.

- Explanation: There are 42 equally likely outcomes and 27 are favorable, so the probability is 27/42=9/14.
- Answer: `9/14`

## 13. probability-019-validation-count_ratio-009
*validation · count_ratio · wording 2 · irreducible*

A box contains 5 silver coins and 26 copper coins. Pick one item uniformly. Find the probability of picking one of the copper coins. Answer an exact fraction.

- Explanation: The total is 26+5=31 equally likely outcomes and 26 are favorable, so the probability is 26/31.
- Answer: `26/31`

## 14. probability-019-validation-count_ratio-004
*validation · count_ratio · wording 3 · reducible*

18 of 22 equally likely parcels are late. If one is selected at random, what is the chance it is late? Answer an exact fraction.

- Explanation: There are 22 equally likely outcomes and 18 are favorable, so the probability is 18/22=9/11.
- Answer: `9/11`

## 15. probability-019-train-residual_weight-055
*train · residual_weight · wording 0 · irreducible*

A spinner has exactly three outcomes alpha, beta and gamma with integer weights totaling 43. alpha has weight 1 and beta has weight 5. Probabilities are proportional to weight. What is P(gamma)? Answer an exact fraction.

- Explanation: The remaining weight for gamma is 43-1-5=37, so P(gamma)=37/43.
- Answer: `37/43`

## 16. probability-019-train-residual_weight-073
*train · residual_weight · wording 0 · reducible*

A spinner has exactly three outcomes low, medium and high with integer weights totaling 27. low has weight 3 and medium has weight 3. Probabilities are proportional to weight. What is P(high)? Answer an exact fraction.

- Explanation: The remaining weight for high is 27-3-3=21, so P(high)=21/27=7/9.
- Answer: `7/9`

## 17. probability-019-train-residual_weight-068
*train · residual_weight · wording 1 · irreducible*

Three mutually exclusive, exhaustive outcomes A, B and C have weights summing to 34. Given weight 10 for A and weight 11 for B, and probability proportional to weight, find P(C). Answer an exact fraction.

- Explanation: The remaining weight for C is 34-10-11=13, so P(C)=13/34.
- Answer: `13/34`

## 18. probability-019-train-residual_weight-050
*train · residual_weight · wording 1 · reducible*

Three mutually exclusive, exhaustive outcomes alpha, beta and gamma have weights summing to 40. Given weight 1 for alpha and weight 1 for beta, and probability proportional to weight, find P(gamma). Answer an exact fraction.

- Explanation: The remaining weight for gamma is 40-1-1=38, so P(gamma)=38/40=19/20.
- Answer: `19/20`

## 19. probability-019-train-residual_weight-021
*train · residual_weight · wording 2 · irreducible*

A weighted device lands on alpha, beta or gamma only. The weights add up to 41; alpha weighs 21 and beta weighs 3. With probability proportional to weight, what is the probability of gamma? Answer an exact fraction.

- Explanation: The remaining weight for gamma is 41-21-3=17, so P(gamma)=17/41.
- Answer: `17/41`

## 20. probability-019-train-residual_weight-063
*train · residual_weight · wording 2 · reducible*

A weighted device lands on red, green or blue only. The weights add up to 46; red weighs 7 and green weighs 3. With probability proportional to weight, what is the probability of blue? Answer an exact fraction.

- Explanation: The remaining weight for blue is 46-7-3=36, so P(blue)=36/46=18/23.
- Answer: `18/23`

## 21. probability-019-train-residual_weight-058
*train · residual_weight · wording 3 · irreducible*

P and Q carry weights 2 and 33; the only other outcome, R, carries the rest of a total weight of 44. Each outcome occurs with probability equal to its weight over 44. What is P(R)? Answer an exact fraction.

- Explanation: The remaining weight for R is 44-2-33=9, so P(R)=9/44.
- Answer: `9/44`

## 22. probability-019-train-residual_weight-004
*train · residual_weight · wording 3 · reducible*

P and Q carry weights 25 and 1; the only other outcome, R, carries the rest of a total weight of 44. Each outcome occurs with probability equal to its weight over 44. What is P(R)? Answer an exact fraction.

- Explanation: The remaining weight for R is 44-25-1=18, so P(R)=18/44=9/22.
- Answer: `9/22`

## 23. probability-019-train-residual_weight-119
*train · residual_weight · wording 4 · irreducible*

A machine picks exactly one of three categories, alpha, beta or gamma, with probability proportional to integer weights. Total weight is 21. alpha: 10, beta: 6. What is the probability of gamma? Answer an exact fraction.

- Explanation: The remaining weight for gamma is 21-10-6=5, so P(gamma)=5/21.
- Answer: `5/21`

## 24. probability-019-train-residual_weight-113
*train · residual_weight · wording 4 · reducible*

A machine picks exactly one of three categories, low, medium or high, with probability proportional to integer weights. Total weight is 36. low: 4, medium: 11. What is the probability of high? Answer an exact fraction.

- Explanation: The remaining weight for high is 36-4-11=21, so P(high)=21/36=7/12.
- Answer: `7/12`

## 25. probability-019-train-residual_weight-048
*train · residual_weight · wording 5 · irreducible*

Outcomes P, Q and R are exhaustive and mutually exclusive. Weights: P 15, Q 18, total 41. Probability is weight divided by total. Find P(R). Answer an exact fraction.

- Explanation: The remaining weight for R is 41-15-18=8, so P(R)=8/41.
- Answer: `8/41`

## 26. probability-019-train-residual_weight-018
*train · residual_weight · wording 5 · reducible*

Outcomes P, Q and R are exhaustive and mutually exclusive. Weights: P 12, Q 2, total 18. Probability is weight divided by total. Find P(R). Answer an exact fraction.

- Explanation: The remaining weight for R is 18-12-2=4, so P(R)=4/18=2/9.
- Answer: `2/9`

## 27. probability-019-validation-residual_weight-007
*validation · residual_weight · wording 0 · irreducible*

A spinner has exactly three outcomes U, V and W with integer weights totaling 24. U has weight 4 and V has weight 1. Probabilities are proportional to weight. What is P(W)? Answer an exact fraction.

- Explanation: The remaining weight for W is 24-4-1=19, so P(W)=19/24.
- Answer: `19/24`

## 28. probability-019-validation-residual_weight-004
*validation · residual_weight · wording 3 · reducible*

low and medium carry weights 2 and 2; the only other outcome, high, carries the rest of a total weight of 38. Each outcome occurs with probability equal to its weight over 38. What is P(high)? Answer an exact fraction.

- Explanation: The remaining weight for high is 38-2-2=34, so P(high)=34/38=17/19.
- Answer: `17/19`

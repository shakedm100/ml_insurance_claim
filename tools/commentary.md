<!-- data -->
**What I found**

Most drivers cost nothing: 64.9% of them cost 0 NIS, while the mean is 3,051 NIS and the maximum is 224,808 NIS. RMSE squares the errors, so the few very large claims dominate it. This is why the RMSE changes a lot from fold to fold in section 5, while the MAE barely moves.

The file also has several data-quality issues, all of which `prepare_data` handles in section 4:
* 1,152 rows spell gender in a non-standard way.
* 682 vehicle values are written with a comma, such as `"22,000"`, which makes pandas read the whole column as text.
* 1,386 rows use 999999 km as a placeholder, and another 4,311 have no mileage at all.
* 636 rows have `has_telematics = 2`, although the field should be 0 or 1.
* 153 drivers have held a license for longer than is possible at their age.

<!-- age_trend -->
**Message to the manager**

> Each extra year of age lowers the expected annual claim cost by about 39 NIS: from 4,228 NIS at 18 to 1,404 NIS at 90. But age on its own explains less than 1% of the differences between drivers. The real pattern is U-shaped: drivers under 25 cost about 5,800 NIS, almost double the average, and costs rise again after 75. There are no drivers under 18 or over 90 in the data, so the dashed parts of the line are only a guess.

The line is a simple way to say that younger drivers cost more, but the final model needs age in a form that can bend. This is why I added features such as age bands and driving experience in section 4.

<!-- decades -->
**Strategy by age group**

| Age group | Observed expensive share | Risk vs average | Strategy |
|---|---|---|---|
| 18-24 | 16.9% | 1.83× | Insure, but charge for the risk. Add a surcharge, require telematics and set a high deductible. Decline sports cars or charge much more for them: the Elastic Net expects 11,416 NIS a year for an 18-year-old in a sports car vs 1,454 NIS in a small car (section 6). |
| 25-29 | 11.6% | 1.26× | Transitional. A moderate surcharge that drops with each claim-free year. |
| 30-59 | 8.1-9.2% | 0.88-1.0× | The core customer base. Standard pricing and loyalty discounts. |
| 60-79 | 6.8-7.0% | 0.73-0.76× | The lowest risk. Attract them actively with targeted discounts. |
| 80+ | 10.5% | 1.14× | Risk rises again. A modest surcharge and yearly renewal. |

**About the normal assumption**

The normal probabilities are too high. For ages 18-24, for example, the formula gives 36.6%, while the observed share is 16.9%. The reason is that cost is far from normally distributed: 65% of drivers cost exactly 0, and a few cost a very large amount. Both columns rank the age groups in the same order, so the strategy doesn't change, but I base it on the observed shares.

<!-- complexity -->
**(a) When does the forest start memorizing?** Below about 20 drivers per leaf. From leaf = 20 to 5, the training RMSE drops by 1,233 NIS but the CV RMSE improves by only 16, so most of what the forest adds is memorized. At leaf = 1 it does harm: the training RMSE drops from 4,682 to 2,409 NIS, while the CV RMSE rises from 6,467 to 6,517 NIS.

**(b) What does the gap say about the noise in the data?** A fully grown forest fits the training rows to 2,409 NIS, yet no setting gets the CV RMSE below 6,467 NIS. This is only 14% better than predicting the average for everyone. So most of the variation in `annual_claim_cost` is not predictable from the application form: two drivers with similar forms can cost 0 NIS and 120,000 NIS. The gap is memorized noise.

**(c) Which leaf size did I choose, and why not the one with the lowest training error?** I chose leaf = 5, which has the lowest CV RMSE. Leaf = 1 has the lowest training error only because it memorizes the training drivers, and that doesn't help with new ones. Leaf = 20 is also reasonable. Its CV RMSE is 6,483 NIS, and leaf = 5 beats it in only 7 of the 10 folds, so the two are statistically tied (sign test p ≈ 0.34).

**(d) What would twice as much data change?** The CV curve would drop mostly on the complex side and the gap would shrink, because noise is harder to memorize when there are more similar drivers to average. The best leaf size would probably be larger. The constant line would not move, and neither would the noise floor, which is the error that no model can go below with these features. More drivers don't make next year's accidents predictable.

<!-- models -->
**Which model is better?**

The Elastic Net. Its RMSE is 6,408 NIS vs 6,467 NIS for the Random Forest, its MAE is 3,423 vs 3,449 NIS, and its R² is 0.276 vs 0.263. The RMSE difference is only 59 NIS on average, but the Elastic Net is better in all 10 folds (sign test p ≈ 0.002), so the gap is small but consistent. Both models clearly beat linear regression, at 6,764 NIS, and predicting the mean, at 7,538 NIS.

**How much do the pairwise products help?**

Without them, the same Elastic Net gets 6,598 NIS, so they improve the RMSE by 190 NIS. The table at the start of section 5 shows why. In nine of the ten countries, drivers with 3 or more prior claims cost 3-3.6 times as much as drivers with none. But US drivers cost far more to begin with, so this adds about 8,000 NIS a year in the US and only about 1,700 NIS in Brazil.

**Tuning**

An `l1_ratio` of 0.9 with α ≈ 9-13 was chosen in 8 of the 10 folds, so the choice is fairly stable. The final model keeps 1,596 of the 2,173 columns.

**Which central measure?**

I use the mean as the summary of all three metrics, because it reflects every fold. RMSE and R² depend on which folds get the few very large claims, so I also checked the median, which one extreme fold cannot distort. The two are close, for example 6,408 vs 6,436 NIS for the Elastic Net's RMSE, and both rank the models the same way. The MAE is more stable, with a std of only 81 NIS.

<!-- enet_age -->
**What this means for management**

* **Age works together with the car.** The age terms on their own are small, for example +20 NIS per standard deviation for new driver. The largest age-related terms are products: +124 NIS for vehicle value × new driver, +87 NIS for engine hp × new driver and +79 NIS for US × 18-24. So young and new drivers are expensive mainly when the car is powerful or expensive, or when they drive in the US.
* **Combined effect (left).** If every driver were 18, the average prediction would be 4,192 NIS. It is 2,771 NIS at 60 and 3,621 NIS at 80. This is the U-shape that the straight line missed.
* **Age matters most for powerful cars (right).** The prediction for sports cars falls from 11,416 NIS at 18 to 6,427 NIS at 60, and rises back to 8,974 NIS at 80. For small cars it falls only from 1,454 NIS to about 1,000-1,100 NIS from 30 on. So the company should price age and car together, and not add the same surcharge to every young driver.

These are associations, not causes. Age, license years and experience are correlated, so the model splits the effect between them. The combined curves are more reliable than any single coefficient.

<!-- outliers -->
**Five of the largest errors** (# is the driver's row number in the dataset)

1. **#2108 (over by 61,673 NIS)** - 19-year-old French woman, 405 hp sports car worth 582,000 NIS, licensed for one year, no claim. Every surcharge for youth, inexperience, power and value applies at once, and a linear model adds them all up. Such drivers are almost absent from the data, so nothing taught the model that these surcharges stop growing. The forest predicted only 23,177 NIS, because it averages real drivers.
2. **#1821 (over by 35,608 NIS)** - 31-year-old US man, SUV used for professional driving, the maximum of 6 prior claims, no mileage reported. Every risk factor points the same way, but he made no claim. The model cannot know the outcome of a single year. Even among the riskiest 10% of drivers, 40% made no claim.
3. **#37523 (under by 192,262 NIS)** - 23-year-old US man, professional pickup, 4 prior claims. He is the most expensive driver in the data, with 224,808 NIS from 4 claims. The model ranked him high, at 32,546 NIS, but cannot know how large a multi-claim year will be.
4. **#596 (under by 96,932 NIS)** - 80-year-old US man, ordinary 138 hp sedan, zero prior claims and zero violations. The model predicted 5,291 NIS, but he cost 102,223 NIS from 3 claims. Nothing in his application hints at it. An application form cannot capture sudden changes, such as in health or eyesight.
5. **#27457 (under by 100,354 NIS)** - 18-year-old German woman, 486 hp sports car, no claims history on record. The model saw the risk and predicted 25,380 NIS. But such drivers are rare in Germany, and the German terms, fitted mostly on cheaper drivers, may pull it down.

**Patterns in the 20 errors**

* **US:** 9 of the 10 largest under-predictions are US drivers, although they are only 22% of the data. US claims are the most expensive. Over-predictions are more spread out, with 5 from the US.
* **Sports cars:** 8 of the 10 largest over-predictions are sports cars, although they are only 4.1% of the data. The under-predictions are 3 pickups, 3 SUVs, 3 sports cars and one sedan.
* **Usage type:** no usage type stands out as much. Commute and leisure lead both groups, as they do in the full data. Professional use is 2 of 10 in each group vs 6% of all drivers.
* **Apart from car type and country, over and under predicted drivers have similar profiles:** mostly young, with powerful cars and many prior claims. What separates them is what happened during the year. The over predicted drivers had a median of 0 claims, and the under predicted drivers had 3.5. The model cannot know this in advance.

<!-- compare -->
**Do the models make the same mistakes?**

Mostly yes: 14 of the Elastic Net's 20 largest errors are also among the forest's 20 largest. They share 9 of the 10 under-predictions but only 5 of the 10 over-predictions. On the Elastic Net's worst 20 drivers, the mean absolute error is 78k NIS for the Elastic Net and 75k NIS for the forest. On the forest's worst 20, it is 78k NIS for the forest and 74k NIS for the Elastic Net. So neither model fixes the other's big misses.

The over-predictions differ. The Elastic Net over-shoots on extreme combinations, such as drivers under 25 in sports cars worth 440,000-580,000 NIS, because its product terms add up linearly where the data is thin. The forest's over-predictions are mostly US drivers, 9 of 10. With only 5 drivers per leaf, one huge claim inflates the prediction.

**Suggested new features**

1. **Prior claim severity** - how much past claims cost in NIS. The number of claims alone cannot tell three scratches from three write-offs.
2. **Telematics driving scores** - a measure of how the driver really drives, such as speeding and hard braking. Over and under predicted drivers look much alike on the application form, so only driving behavior can separate them.
3. **Capped risk terms for rare combinations** - limit how much extra cost an unusual combination can add. For example, the young-driver surcharge would stop growing above a car value of 250,000 NIS.

<!-- flag -->
**The rule: flag a driver if the predicted cost is above 6,000 NIS**

The rule flags 13.9% of drivers with a precision of 37.6%, meaning that 37.6% of the flagged drivers really cost more than 10,000 NIS. This is about 4 times better than flagging at random, which would give 9.2%. The recall is 56.8%, meaning that the rule catches 56.8% of the expensive drivers. The Random Forest is similar, with 37.9% precision and 53.9% recall.

I chose 6,000 NIS because it gives the best balance of precision and recall, measured by F1, among the 7 thresholds I tried. This suits a flag that triggers a review rather than a final decision. The threshold was chosen on the same out-of-fold predictions, so these numbers are slightly optimistic.

Other uses need a different threshold. For automatic declines, I would raise it, because declining a good customer loses revenue. At 10,000 NIS, precision rises to 52% and recall drops to 31%. For requiring telematics, I would lower it, because a mistake costs the customer much less. At 4,000 NIS, recall rises to 75%.

<!-- fairness -->
**What I found**

* **Less accurate slices:** sports cars are 123% above the overall RMSE, pickups 76%, the US 66%, ages 18-24 53% and missing mileage 35%. Men are 6% above and women 8% below. Small cars and the cheap countries are the most accurate.
* **Why:** mostly because error grows with cost. When RMSE is divided by each group's mean cost, the gender gap almost disappears: 2.15 for women and 2.06 for men. There are also only 3,542 young drivers and 1,840 sports cars in the data.
* **Bias matters more for pricing,** because a biased model overcharges or undercharges a whole group. The Elastic Net over-predicts the cheap markets, by 18% of the mean cost in Poland, 21% in Japan and 15% in Brazil. The forest over-predicts them more. The Elastic Net under-predicts the US by 4% and motorcycles by 9%. The likely reason is the penalty, which pulls each country towards the overall pattern. Before deployment I would re-calibrate per country, by scaling each country's predictions to match its real mean cost.
* **Predictions not to trust:** young drivers in US pickups or in expensive sports cars, and drivers with missing mileage or claims history. These should go to manual review.
* **Missing values predict cost, and partly stand in for other traits.** Drivers with missing mileage cost 5,164 NIS on average vs 2,745 NIS for the others. But claims history is missing for every driver in their first year of driving, and for 21% of Brazilian and 15% of Polish drivers vs 4-8% in the other countries. A penalty for it therefore falls partly on nationality and youth.
* **Gender is not used by either model.** Adding it back to the Elastic Net does not improve the CV RMSE, which stays at 6,408 NIS, and using it in insurance pricing is illegal in the EU under the 2011 Test-Achats ruling. Other inputs such as vehicle type are correlated with gender, but the slices show no material effect: the bias is +6 NIS for women and -7 NIS for men. `prepare_data` returns gender only for this check.

<!-- conclusion -->
## Conclusions

* **Result:** the delivered Elastic Net reaches a CV RMSE of 6,408 NIS. This beats linear regression by 5.3% and predicting the mean by 15%. It also beats the Random Forest, at 6,467 NIS, in all 10 folds.
* **What helped most:** risk factors multiply the cost rather than add to it. Adding the product of every pair of features lets the linear model express that, and the penalty keeps 2,173 columns under control.
* **Limits:** most of the variation in an individual driver's cost is not explained by the application form, with R² ≈ 0.28. The model is useful for ranking risk, not for predicting individual claims.
* **Leakage:** no field that is known only after the year is used, and the Elastic Net is tuned inside each training fold. A few small exceptions remain. The numeric range limits in `prepare_data` come from the full file, and the forest's leaf size was picked from the same CV curve it is scored on. The flag threshold was also chosen on the same out-of-fold predictions.

# Shot Difficulty and Conversion in NBA Clutch Situations

Nathaniel Sabbara and Tran Phan. AAI-501, Department of Applied Artificial Intelligence, University of San Diego.

## Question

This project asks whether the record of a single shot is enough to say how an NBA player is likely to shoot when the game is close. Each attempt carries a location, a clock, a score, and a shooter. From that record the analysis estimates the probability the shot is made, then asks whether those probabilities support a statement about the player in the clutch.

The original idea was a lineup comparison: give each of five players a clutch make probability and compare the groups at the end of the game. The shot model is not precise enough for that sum. Adding five uncertain probabilities would pretend to a level of certainty the data do not support. The question that remains is narrower. Given the shots a player takes in the clutch and the shots he takes otherwise, should his clutch percentage be higher or lower than his other shooting, and does the observed change agree?

## Clutch

Clutch follows the NBA definition used for the Kia Clutch Player of the Year: the last five minutes of the fourth quarter or overtime, with the score within five points. In the 2025–26 fourth-quarter and overtime file that is 7,792 of 56,958 shots. Clutch attempts are a few percent of all shots, which is why a make rate on a small sample can swing much more than a model built from location and prior shooting.

## Data

The shot logs are the SportsDataverse release of stats.nba.com data. The season number in each file is the year the season ends, so `shots_2024` is 2023–24. The four files hold 728,332 attempts: 233,789 in 2023–24, 235,140 in 2024–25, 234,876 in 2025–26, and 24,527 from the early weeks of 2026–27. The first three seasons are the training, validation, and test seasons. The 2026–27 slice is still in progress and is kept out of the main test.

Each row identifies the shooter, the team, the period, the time remaining, the shot type, the shot distance, and the court coordinates. Coordinates are in tenths of a foot, with the basket at the origin. The score stored on the row is the score after the shot, so the pre-shot margin has to be rebuilt by walking the game in order. The files do not record the nearest defender or whether the shot was contested. They also do not include the zone labels used on NBA shot charts. Those labels are assigned from the coordinates.

A few columns would reveal the outcome if they were used as inputs. The action type, the shot result, and the assist marker in the play-by-play text are dropped before the models see a row. The assist marker is kept only as a historical rate, computed from shots that had already been taken.

## What the analysis does

The analysis lives in `nba_clutch_pipeline.ipynb`.

Court coordinates are turned into a basic zone, a side of the floor, and a distance band. The zones are the restricted area, the rest of the paint, midrange, the corner three, the above-the-break three, and backcourt. A player’s recent shooting is summarized as two pre-shot field-goal percentages, one overall and one in the zone of the current attempt. Both are shrunk toward the 2023–24 league mean so that a player with a handful of attempts is not treated as a finished shooter. Within-game totals were computed and then left out of the models. On the holdout set they did not change the results.

Players are grouped by the shots they take in the first three quarters, before the fourth-quarter attempts the later models score. K-means is fit on the 355 players who took at least 100 such shots in 2023–24. Four groups are kept and named from the centroids after the fit: perimeter spacers, rim-running bigs, off-dribble creators, and a stretch group that mixes interior and perimeter attempts. The spacers take about 63.5% of their shots from three and are assisted on about 82.5% of their makes. The bigs take about 68.1% of their shots in the restricted area. The stretch group is split almost evenly between the restricted area (35.6%) and three-point range (36.7%). A two-group solution separates the players more cleanly on a silhouette score, but four groups are the ones that still correspond to recognizable roles. The first two principal components account for about 78% of the variation in those profiles.

Three supervised models then estimate whether a fourth-quarter or overtime shot goes in. They share the same inputs: distance and angle from the basket, the two court coordinates, time remaining, score margin, home or away, overtime, a lane indicator, the two prior make rates, the basic zone, the shot mechanic, and the player’s role. There is no player-specific coefficient. Logistic regression, k-nearest neighbors, and a small feedforward network are trained on 2023–24, tuned on 2024–25, and tested on 2025–26. The nearest-neighbor model uses distance weights, and the neighbor count is chosen on the validation season. The network is the feedforward form in Poole and Mackworth: two hidden layers, dropout, and Adam. On the 2025–26 holdout, logistic regression and the network are tied, each with a ROC area of .665 on all fourth-quarter and overtime shots. The nearest-neighbor model is just behind, at .653. On clutch shots only, logistic regression reaches .676. The extra layers did not buy a better ranking than the linear model.

Most of that ranking is a reading of where the shot is taken. Distance from the basket and the historical make rate in that zone move together (r = −.81). A model that sees only the zone already reaches a ROC area near .64. The remaining inputs move the result by a small amount.

## Expected change and observed change

A separate pair of logistic regressions, one fit to clutch shots and one fit to every other shot, compares the make rate expected in the clutch with the make rate that was observed. These two models omit the role label, because that label was built from early-quarter shots in the same season. They train on 2023–24 and 2024–25 (453,085 non-clutch shots and 15,844 clutch shots) and are scored on 2025–26. The holdout ROC areas are .655 outside the clutch and .673 inside it.

For the 89 players with at least 30 clutch attempts and 100 other attempts in 2025–26, the expected change and the observed change move in the same direction about 74% of the time (Pearson r = .33). Always predicting a decline would have been right about 70% of the time, because the average player did shoot a little worse on the clutch shots he actually took. The models’ predicted changes stay in a narrow band, about +3 points to −11 points. The observed changes run from about +14 points to about −27 points. Wendell Carter Jr. has the largest predicted increase. Giannis Antetokounmpo has the largest predicted decline. Both show up, in the same direction, in the shots that were actually taken.

An earlier ranking compared observed clutch field-goal percentage with the network’s expected make rate. Anthony Edwards led that list: 54.8% on 93 clutch shots, against an expected make rate of 42.1%. That gap is the residual the features did not explain. It is not a measurement of how much better he is than the model in general.

## Scope

The methods are those in Poole and Mackworth, *Artificial Intelligence: Foundations of Computational Agents* (3rd ed.): k-means, logistic regression, nearest neighbors, and a feedforward network. The ROC area stays near .66 because the files do not record the defender or the contest. The written report is the course paper of the same title. The notebook is the analysis.

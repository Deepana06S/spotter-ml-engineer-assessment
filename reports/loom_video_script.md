# Loom Presentation Script (2-3 minutes)

## Recording checklist
- [ ] Camera on
- [ ] Screen sharing enabled
- [ ] VS Code project visible
- [ ] README and code demonstrated
- [ ] Prediction output displayed
- [ ] December chart displayed
- [ ] Technical report briefly shown
- [ ] Public GitHub repository URL shown
- [ ] Presentation is 2-3 minutes

## Script

Hello, my name is Deepana. Welcome to my Spotter Machine Learning Engineer assessment. I am presenting the freight-rate prediction project that I developed, tested, and published to GitHub. The objective is to estimate the posted freight rate for individual truck loads.

I worked with a development dataset containing 48,000 loads from January through October 2025. Each record included pickup and delivery cities, coordinates, distance, equipment, weight, date, market index, quote signal, and actual posted rate. I also used a separate November validation set containing 12,000 loads. November has no labels, so I cannot calculate November accuracy.

The main data-quality issues were sign-flipped weights, missing weights and market values, and missing coordinates. I normalized weights to positive values, imputed weight using equipment medians, populated coordinates through a city lookup trained on development data, and used a calendar Ridge model for missing market indices.

For features, I used distance transformations, weight, market index, geographic coordinates and distance, route direction, day of week, month and quarter position, and quarter-end indicators. I also included equipment type and interactions with distance and weight.

The model is a hybrid. Its first stage is a weighted Huber parametric model that captures smooth distance, geographic, equipment, trend, and quarter-end effects. The second stage is a LightGBM Huber model that learns nonlinear residual patterns without overriding the linear trend.

I validated chronologically. I held out August, September, and October, and also tested a two-month horizon and unseen cities. Development MAE ranged from about eighty-one dollars in August to ninety-eight dollars in October. The September-to-October MAE was ninety-two dollars seventy-two, and the unseen-city October MAE was ninety-nine dollars seventy-two.

Finally, I trained the same model on the full January-to-October development set and generated predictions for all 12,000 November loads. I also generated one fixed Lexington-to-Fort-Wayne route prediction for every day in December 2025. The official scorer validated all required schemas and fixed inputs and generated the December chart. The source code, README, report, test suite, and prediction outputs are published at https://github.com/Deepana06S/spotter-ml-engineer-assessment.

In conclusion, the project includes a validated pipeline, test suite, technical report, prediction files, and scorer output. The final November accuracy will be known only after Spotter evaluates the unlabeled submissions.

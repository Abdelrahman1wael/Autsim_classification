# 5.4-5.6 Results, Phases, and Training/Testing Plots

- **Chapter:** An intuitive ensemble modelling with X-AI architecture for autism classification
- **Authors:** Samuel Sandeep, Amritpal Singh, Aditya Khamparia
- **Book Pages:** 69-78 (PDF pages 14-23)

---

<!-- Book page 69 -->
﻿An intuitive ensemble modelling with X-AI architecture  69
	
5.	Update the LIME and Ensemble weights
•	 G
g x
 . /∑ with all possible prediction chances on the Loss func-
tion L.
5.3.4  Experimental setup
In our experimental setup, we employed the popular scikit-learn library 
to conduct case studies on LIME with an Ensemble Algorithm and LSTM 
for autism classification. We utilized a data set suitable for this task, and 
after preprocessing steps such as handling missing values and encoding cat-
egorical variables, we split the data into training and testing sets using the 
train_test_split function from scikit-learn. The split was configured to be 
80% for training and 20% for testing, ensuring a representative distribu-
tion of instances in both sets. A consistent random seed was employed to 
maintain reproducibility across experiments. For the ensemble algorithm, 
we selected the Random Forest classifier as our base model. We trained 
the ensemble model on the training set for 100 and 300 epochs, respec-
tively. Concurrently, an LSTM model tailored for autism classification was 
designed and trained using the same training split and epoch configurations.
After training, we evaluated the models on the testing set using scikit-
learn’s evaluation metrics. Remarkably, both the ensemble model and the 
LSTM model achieved an impressive overall accuracy of 95%. This high 
accuracy underscores the effectiveness of the selected models in capturing 
the patterns within the autism dataset. Following the training and testing 
phases, LIME was applied to both models to generate local explanations 
for individual predictions. The number of perturbed samples was set, and a 
similarity metric was employed to assess the proximity of these samples to 
the original instances. Local ensemble and LSTM models were then trained 
using the weighted perturbed samples. Interpretability models, such as lin-
ear regression, were fitted to the perturbed samples’ predictions to offer 
insights into the decision-making processes of the complex ensemble and 
LSTM models. The entire experimental setup was repeated for both 100 
and 300 training/testing epochs to comprehensively assess the models’ 
interpretability and performance across different training durations.
5.4  RESULTS AND DISCUSSION
Developing a strong ensemble LSTM model for autism classification requires 
numerous steps to get a complete and interpretable answer. The first step 
involves data collection, which includes behavioural tests and demographic 
data. Data quality tests and preparation handle missing data, outliers, and 
inconsistencies by encoding categorical variables for compatibility. After 

<!-- Book page 70 -->
70  Samuel Sandeep et al.﻿
that, scikit-learn’s train_test_split allocates a large piece of the dataset for 
model training. Selecting relevant models like Random Forest or Gradient 
Boosting and designing a specific LSTM architecture create ensemble and 
LSTM models.
The third step is model fusion and prediction. Strategies for merging 
ensemble and LSTM predictions include averaging probability and stack-
ing. After applying the models to the testing data set, conventional classifi-
cation criteria assess their performance. Local Interpretable Model-agnostic 
Explanations (LIME) improve interpretability at the fourth stage. LIME 
perturbs characteristics and observes model predictions to develop local 
explanations for individual forecasts. Train interpretability models like lin-
ear regression on modified data to see how attributes affect predictions.
The final model is validation and iteration. Validation measures ensure 
the correctness and generalization of the testing data set. Iterative refining 
uses interpretability and model evaluation insights, thus improving model 
performance and interpretability by adjusting hyperparameters, feature 
engineering, or adding data sources. This complete technique produces a 
strong ensemble LSTM model that properly predicts and delivers valuable 
insights into its autism categorization decision-making process.
5.4.1  Data acquisition and preprocessing
Data collection: Acquiring data for autism classification involves collecting 
a diverse data set containing relevant features. This may include behavioural 
assessments, medical history, and demographic information. The data set 
should be comprehensive and representative of the target population.
Data quality check and preprocessing: Ensuring data quality is para-
mount. Conduct a thorough check for missing values, outliers, and incon-
sistencies. Clean the data set by imputing missing values and addressing 
outliers. Feature engineering techniques can be employed to extract valu-
able information, and categorical variables are encoded for compatibility 
with machine learning models.
5.4.2  Train-test split and model construction
Data splitting: Split the preprocessed data set into training and testing sets 
using techniques like the train_test_split function from scikit-learn. The 
split ratio, such as 80/20 or 70/30, is chosen to allocate a sufficient amount 
of data for model training and testing.
Ensemble and LSTM model construction: Select an ensemble model, like 
Random Forest or Gradient Boosting, and construct an LSTM model spe-
cifically tailored for autism classification. Design the architecture of the 
LSTM model, specifying layers, units, activation functions, and regulariza-
tion techniques. Train both models using the training data set.

<!-- Book page 71 -->
﻿An intuitive ensemble modelling with X-AI architecture  71
5.4.3  Model fusion and prediction
Combining predictions: After training the ensemble and LSTM models, 
develop a strategy to combine their predictions effectively. This could 
involve averaging probabilities, using stacking methods, or employing a 
voting mechanism to create a unified prediction approach.
Making predictions: Apply the trained ensemble LSTM model to the test-
ing data set for making predictions. Evaluate the model’s performance using 
standard classification metrics like accuracy, precision, recall, and F1-score. 
This step assesses how well the model generalizes to new, unseen data.
5.4.4  Interpretability with LIME
LIME for local explanations: Apply Local Interpretable Model-agnostic 
Explanations (LIME) to generate local explanations for specific predictions. 
Perturb the features of individual instances and observe how the model’s 
prediction changes. This provides insights into the model’s decision-making 
process on a case-by-case basis.
Interpretability model: Train interpretable models, such as linear regres-
sion, locally using the perturbed samples generated by LIME. These models 
serve as proxies for the complex ensemble LSTM model, offering interpre-
table insights into how specific features influence predictions.
5.4.5  Validation and iteration
Model evaluation: Assess the overall performance of the ensemble LSTM 
model using validation metrics. Ensure that the model achieves a satisfac-
tory level of accuracy and generalization on the testing dataset.
Iterative refinement: Iteratively refine the model based on the insights 
gained from the interpretability stage and model evaluation. Adjust hyper-
parameters, feature engineering strategies, or even consider additional data 
sources to improve model performance and interpretability.
This comprehensive approach, spanning data acquisition to prediction 
and interpretation, ensures a robust and interpretable ensemble LSTM 
model for autism classification. Each stage is critical in building a model 
that not only predicts accurately but also provides meaningful insights into 
its decision-making process.​
5.5  PHASES 1 AND II
In the initial phase of data acquisition in Figure 5.2 mentioned from the 
UCI website, which focused on selecting a relevant data set for autism clas-
sification. This involves navigating the UCI Machine Learning Repository 
or the UCI Center for Machine Learning and Intelligent Systems, choosing 

<!-- Book page 72 -->
72  Samuel Sandeep et al.﻿
Figure 5.2  ML based X-AI.

<!-- Book page 73 -->
﻿An intuitive ensemble modelling with X-AI architecture  73
a data set that contains features pertinent to autism diagnosis, and down-
loading it in a suitable format, such as CSV or ARFF. Once obtained, the 
data set is loaded into a Pandas DataFrame in Python, providing a founda-
tion for subsequent preprocessing steps.
The preprocessing stage in Figure 5.3 involves essential data cleaning 
and formatting. Missing values are addressed through either imputation 
or removal of affected rows or columns, ensuring the data set’s integrity. 
Categorical variables are encoded into a numerical format to make them 
compatible with machine learning models. Subsequently, an ensemble algo-
rithm, particularly boosting, is employed as a filter to transform the data 
into real integer scores. This boosting filter, such as AdaBoost, is trained 
on the preprocessed data set, assigning scores to instances based on their 
complexity. These real integer scores serve as valuable features, capturing 
the nuanced relationships within the data and enhancing the model’s ability 
to discern patterns related to the type of autism test conducted. The integra-
tion of boosting not only aids in feature transformation but also contributes 
to the overall predictive capacity of the subsequent machine learning model. 
Adjustments to parameters and careful evaluation of model performance 
ensure the effectiveness of this integrated approach in the context of autism 
classification based on the specific test conducted.
In Figure 5.4, the utilization of Seaborn, which is a powerful data visu-
alization library in Python, creates a cluster map representing the relation-
ships and patterns within a subset of the data set. In this example, the 
specified columns (“A1_Score,” “A2_Score,” ..., “Class/ASD”) from the 
Data Frame are visualized using a cluster map.
The cluster map is effective for understanding data relationships as it 
employs hierarchical clustering to group similar rows and columns together. 
The colormap ‘viridis’ is applied to highlight variations in the numerical 
values, and the clustering method ‘average’ is chosen to determine the dis-
tance between clusters. Setting ‘col_cluster’ to False ensures that columns 
are not clustered, focusing on the inherent structure within the specified 
subset.
By converting binary values to numerical format, the cluster map pro-
vides insights into potential patterns and dependencies among the selected 
features. For instance, it may reveal whether certain combinations of scores 
or age groups exhibit distinct characteristics. The resulting visualization 
offers an intuitive representation of the data set’s structure, aiding in the 
identification of potential correlations and facilitating a deeper understand-
ing of the interplay between variables in the context of autism classification.
5.6  TRAINING AND TESTING PLOTS
In the context of ensemble-based LSTM classification with a training dura-
tion of 100 epochs, the model undergoes iterative optimization over the 

<!-- Book page 74 -->
74  Samuel Sandeep et al.﻿
Figure 5.3  After preprocessing using boosting filter.

<!-- Book page 75 -->
﻿An intuitive ensemble modelling with X-AI architecture  75
entire training data set. Throughout these epochs, the model aims to min-
imize its training loss, traversing from an initial value of 0.6 to a more 
refined and minimal value of 0.0004. This reduction in training loss signi-
fies the gradual improvement of the model’s ability to capture underlying 
patterns and features within the training data. Simultaneously, the accu-
racy of the model on the training set steadily climbs from an initial value of 
84.89% to a perfect accuracy of 100%, reflecting the increasing proficiency 
of the ensemble LSTM in correctly classifying instances within the training 
data. The equal traversing of loss and improvement in accuracy over the 
100 epochs underscore the model’s learning process, as it becomes more 
adept at representing the complexities inherent in the data set (Figure 5.5).
On the testing front, the ensemble LSTM undergoes evaluation over the 
same 100 epochs, but with distinct loss and accuracy trajectories. The test-
ing loss starts at a higher initial value of 0.45, demonstrating the mod-
el’s initial struggle to generalize well to unseen data. However, through 
the training epochs, the testing loss consistently decreases, mirroring the 
refinement observed in the training loss. The testing loss concludes at an 
impressive minimal value of 0.0003, indicating the ensemble LSTM’s 
strong generalization capability. Concurrently, the testing accuracy experi-
ences a notable improvement, starting at 92.45% and ultimately reaching 
a perfect accuracy of 100%. This upward trajectory in accuracy showcases 
Figure 5.4  The score of A1–A3 tests for autism indicating the correct and wrong 
responses with the 300 patients.

<!-- Book page 76 -->
76  Samuel Sandeep et al.﻿
the model’s ability to effectively apply its learned patterns to previously 
unseen data, reinforcing the ensemble LSTM’s robustness and generaliza-
tion performance.
In Figure 5.6, where false negatives (FN) and false positives (FP) are both 
zero, the confusion matrix reflects an exceptional performance of the clas-
sification model. This ideal matrix signifies that the model has made no 
misclassifications, correctly identifying all positive and negative instances 
in the dataset. The absence of false negatives implies that every actual 
positive instance has been successfully identified as positive by the model, 
demonstrating perfect sensitivity or recall. Simultaneously, the lack of false 
positives indicates that there are no instances wrongly classified as positive, 
resulting in a flawless specificity measure. The precision, measuring the 
Figure 5.5  The overall performance epochs with validation and training loss-accuracy 
plots. Best validation loss: 0.0003; best validation accuracy: 1.0000.

<!-- Book page 77 -->
﻿An intuitive ensemble modelling with X-AI architecture  77
accuracy of positive predictions, is also perfect, underscoring the model’s 
ability to make precise and accurate classifications.
In summary, a confusion matrix with zero false negatives and zero false 
positives signifies a model with impeccable performance. The absence of 
misclassifications indicates that the model has achieved both high sensitiv-
ity and specificity, making it highly reliable in distinguishing between posi-
tive and negative instances in the classification task.
Overall model comparison: Table 5.2 presents a comprehensive compari-
son of various models in terms of accuracy, sensitivity, specificity, F1-score, 
recall, and precision. Among these, the proposed models, especially 
Figure 5.6  The proposed ensemble classifier with a confusion chart.
Table 5.2  Tabulations
Algorithms
ACCURACY
Sensitivity
Specificity
F1-Score
Recall
Precision
LIME+M-Net [1]
92.56
95.56
90.10
90.41
94.23
91.52
LIME-CNN [7]
94.52
94.52
91.52
93.14
91.42
93.7
LIME+LSTM [22]
91.5
91.5
92.4
93.1
92.8
93.165
HYBRID [20]
94.84
94.84
93.91
93.26
91.9
92.73
Proposed
LSTM
95.7
96.47
97.18
98.1
97.9
98.5
Proposed
LSTM+ENS(XAI)
99.992
99.92
99.2
99.81
99.87
99.96

<!-- Book page 78 -->
78  Samuel Sandeep et al.﻿
“Proposed LSTM+ENS(XAI),” stand out as the top performers, achieving 
the highest accuracy (99.992%) and excelling in all other metrics. These 
models outperform existing approaches, including LIME with different 
neural network architectures (M-Net, CNN, LSTM) and a hybrid model. 
The robustness of the proposed LSTM models suggests their effectiveness 
in autism classification.
Importance of X-AI in design analysis: The significance of explainable 
artificial intelligence (X-AI) becomes evident in the superior performance 
of models incorporating it, such as “Proposed LSTM+ENS(XAI).” XAI 
enhances the interpretability and transparency of the models, contribut-
ing to their overall accuracy and effectiveness. In the context of autism 
classification, where model decisions impact patient well-being, the inter-
pretability provided by XAI is crucial for building trust among healthcare 
practitioners and end-users. The proposed models showcase that a combi-
nation of advanced neural network architectures with ensemble methods 
and XAI leads to not only high accuracy but also meaningful insights into 
the decision-making process.
Conclusion on metrics: The proposed LSTM models demonstrate excep-
tional performance across all metrics, including accuracy, sensitivity, speci-
ficity, F1-Score, recall, and precision. The ensemble model, “Proposed 
LSTM+ENS(XAI),” achieves the highest accuracy of 99.992%, highlight-
ing its effectiveness in accurately classifying autism cases. The importance 
of sensitivity and specificity is emphasized, ensuring a balance between cor-
rectly identifying positive and negative instances. Furthermore, the high 
F1-score, recall, and precision values affirm the robustness of the proposed 
models, reinforcing their suitability for practical applications in autism 
classification. Overall, the combination of advanced neural network archi-
tectures, ensemble techniques, and XAI proves to be a promising approach 
for developing accurate and interpretable models in healthcare contexts.
5.7  CONCLUSION
The tabulated metrics and other performance aspects highlight the crucial 
role of explainable artificial intelligence (X-AI) in the design, performance, 
and implementation of autism classification models. In comparison to other 
State-of-the-Art (SOA) algorithms, the incorporation of X-AI techniques, 
as evidenced by the proposed ensemble LSTM model, has demonstrated 
superior accuracy, sensitivity, specificity, and overall classification efficacy. 
The inclusion of interpretability mechanisms through X-AI provides mean-
ingful insights into the decision-making process of the model, fostering 
trust and understanding among end-users, particularly in sensitive domains 
such as healthcare.
X-AI becomes instrumental in unveiling the black-box nature of com-
plex models, allowing practitioners to comprehend how specific features 


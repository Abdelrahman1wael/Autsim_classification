# 5.3 Methodology

- **Chapter:** An intuitive ensemble modelling with X-AI architecture for autism classification
- **Authors:** Samuel Sandeep, Amritpal Singh, Aditya Khamparia
- **Book Pages:** 61-69 (PDF pages 6-14)

---

<!-- Book page 61 -->
﻿An intuitive ensemble modelling with X-AI architecture  61
preferences and the gut microbiome suggest the need for deeper exploration 
of dietary interventions in ASD.
While Bruno et al. [14] identified new genetic candidates associated with 
autism/intellectual disability, there is a pressing need for research on the 
functional implications of these newly identified candidates. The proposed 
use of data mining tools for early ASD detection by Abdulrazzaq et al. 
[15] necessitates validation and refinement. Diniz et al.’s [16] examination 
of early identification and diagnosis in individuals with Down syndrome 
underscores the need for tailored screening and diagnostic tools for comor-
bid conditions.
The specificity and sensitivity of MRI in ASD diagnosis, as reviewed by 
Rafiee et al. [17], require further investigation. Sheldrick’s editorial [18] 
calls for comprehensive and standardized evaluation metrics for early detec-
tion. Finally, MacFarlane et al.’s [19] demonstration of improved accuracy 
through the combination of voice and language features suggests the poten-
tial of multimodal approaches for enhanced autism detection.
In conclusion, these studies collectively contribute to advancing our 
understanding of ASD detection in Table 5.1 mentioned.
5.3  METHODOLOGY
The overall design process involving Local Interpretable Model-agnostic 
Explanations (LIME) within an ensemble pipeline comprising machine 
learning (ML) and Long Short-Term Memory (LSTM) models for the pre-
diction and classification of autism is a meticulous approach to enhance 
both accuracy and interpretability. LIME operates by generating locally 
faithful explanations for individual predictions, making it particularly use-
ful when integrated into ensemble frameworks. In this design, the ensemble 
pipeline combines the strengths of diverse ML models and LSTM for a 
comprehensive understanding of autism-related patterns in data.
The process begins with the ensemble making predictions on autism-
related data, where the inherent complexity of models like LSTM is com-
plemented by the diversity of traditional ML models. LIME is then applied 
locally to perturb instances, generating interpretable surrogate models for 
each prediction. These surrogate models, being simpler and more under-
standable, provide insights into the decision boundaries of the complex 
ensemble. The ensemble’s predictions are subsequently explained on a 
local level, revealing feature importance and decision logic for individual 
instances.
The combination of ML models and LSTM within the ensemble allows 
for capturing both structured and sequential patterns in the data. LIME, by 
providing local explanations, bridges the gap between the ensemble’s inher-
ent complexity and the need for interpretability. The ensemble’s aggregated 

<!-- Book page 62 -->
62  Samuel Sandeep et al.﻿
Table 5.1  Contributions and findings in XAI
Author
Title
Year
Contributions
Key findings
Research gap
Perochon S, et al.
Early detection of autism using 
digital behavioral phenotyping
2023
Proposing digital 
behavioural 
phenotyping for early 
autism detection
Demonstrated the 
potential of digital 
phenotyping for early 
autism detection
Further validation and 
integration of digital 
phenotyping methods
Hussain A, et al.
Sociocultural factors associated 
with detection of autism 
among culturally diverse 
communities
2023
Examining 
sociocultural factors 
influencing autism 
detection in Australia
Highlighted the impact 
of sociocultural 
factors on autism 
detection
Need for strategies to 
improve autism 
detection in diverse 
communities
Farooq MS, et al.
Detection of autism spectrum 
disorder (ASD) in children 
and adults using machine 
learning
2023
Application of machine 
learning for ASD 
detection
Demonstrated the 
feasibility of machine 
learning in detecting 
ASD in both children 
and adults
Further refinement 
and validation of 
machine learning 
models
Engelhard MM, et 
al.
Predictive value of early autism 
detection models based on 
electronic health record data
2023
Utilizing electronic 
health record data for 
early autism 
detection
Found potential 
predictive value in 
early autism 
detection models 
using EHR data
Need for integration 
of EHR data into 
routine autism 
screening
Jacob SG, et al.
Feature signature discovery for 
autism detection: An 
automated machine learning-
based feature ranking
2023
Automated machine 
learning for feature 
ranking in autism 
detection
Proposed an 
automated feature 
ranking framework 
for autism detection
Further validation and 
application of the 
proposed framework
(Continued)

<!-- Book page 63 -->
﻿An intuitive ensemble modelling with X-AI architecture  63
Table 5.1  (Continued)
Author
Title
Year
Contributions
Key findings
Research gap
Guillon Q, et al.
Determinants of satisfaction 
with the detection process of 
autism in Europe
2022
Investigating 
satisfaction with the 
autism detection 
process in Europe
Identified factors 
influencing 
satisfaction with the 
autism detection 
process
Need for standardized 
and effective autism 
detection processes
Revah O, et al.
Maturation and circuit 
integration of transplanted 
human cortical organoids
2022
Studying maturation 
and integration of 
transplanted human 
cortical organoids
Explored the 
maturation and 
integration of 
transplanted human 
cortical organoids
Further understanding 
of organoid 
integration in neural 
circuits
Qin C, et al.
Autism detection based on 
multiple time scale model
2022
Proposal of an autism 
detection model 
based on multiple 
time scales
Introduced a novel 
approach using 
multiple timescales 
for autism detection
Validation and 
comparison with 
existing detection 
models.
Srikantha P, et al.
The possible role of the 
microbiota-gut-brain-axis in 
autism spectrum disorder
2019
Exploring the role of 
the microbiota-gut-
brain-axis in ASD
Suggested a potential 
link between the 
microbiota–gut–brain 
axis and ASD
Need for further 
research on the 
microbiome’s role in 
autism
González MC, et 
al.
Autism spectrum disorder: 
Clinical diagnosis and ADOS 
test
2019
Examining the clinical 
diagnosis and the 
ADOS test for ASD
Discussed clinical 
aspects of ASD 
diagnosis and the use 
of the ADOS test
Improving clinical 
diagnostic tools for 
ASD
(Continued)

<!-- Book page 64 -->
64  Samuel Sandeep et al.﻿
Table 5.1  (Continued)
Author
Title
Year
Contributions
Key findings
Research gap
Miller LE, et al.
Characteristics of toddlers 
with early versus later 
diagnosis of autism spectrum 
disorder
2021
Comparing 
characteristics of 
toddlers with early 
and later ASD 
diagnosis
Identified differences 
in characteristics 
based on the timing 
of ASD diagnosis
Need for early 
intervention 
strategies for 
late-diagnosed 
toddlers
MacDuffie KE, et 
al.
Presymptomatic detection and 
intervention for autism 
spectrum disorder
2021
Examining 
presymptomatic 
detection and 
intervention for ASD
Explored the potential 
of presymptomatic 
detection and 
intervention in ASD
Further validation and 
long-term assessment 
of presymptomatic 
intervention
Yap CX, et al.
Autism-related dietary 
preferences mediate autism-
gut microbiome associations
2021
Investigating the 
associations between 
autism-related dietary 
preferences and the 
gut microbiome
Found correlations 
between dietary 
preferences and the 
gut microbiome in 
autism
Further exploration of 
dietary interventions 
in ASD
Bruno LP, et al.
New candidates for autism/
intellectual disability identified 
by whole-exome sequencing
2021
Identification of new 
candidates for autism/
intellectual disability 
using whole-exome 
sequencing
Discovered new 
potential genetic 
candidates associated 
with autism/
intellectual disability
Exploration of the 
functional 
implications of newly 
identified genetic 
candidates
Abdulrazzaq AA, 
et al.
Early detection of autism 
spectrum disorders (ASD) 
with the help of data mining 
tools
2022
Utilizing data mining 
tools for early 
detection of ASD
Proposed the use of 
data mining tools for 
early ASD detection
Validation and 
refinement of data 
mining tools for ASD 
detection
(Continued)

<!-- Book page 65 -->
﻿An intuitive ensemble modelling with X-AI architecture  65
Table 5.1  (Continued)
Author
Title
Year
Contributions
Key findings
Research gap
Diniz NLF, et al.
Autism and Down syndrome: 
early identification and 
diagnosis
2022
Early identification and 
diagnosis of autism in 
individuals with 
Down syndrome
Examined the 
challenges and 
strategies for early 
identification of 
autism in Down 
syndrome
Need for tailored 
screening and 
diagnostic tools for 
comorbid conditions
Rafiee F, et al.
Brain MRI in autism spectrum 
disorder: Narrative review 
and recent advances
2022
Reviewing the use of 
brain MRI in ASD
Summarized recent 
advances in using 
brain MRI for ASD 
diagnosis
Further research on 
the specificity and 
sensitivity of MRI in 
ASD diagnosis
Sheldrick RC.
Editorial: Evaluating the success 
of early detection of autism: 
It’s time to move beyond the 
median
2022
Editorial discussing the 
evaluation of early 
autism detection
Advocated for moving 
beyond median-based 
evaluation methods 
for early autism 
detection
Need for 
comprehensive and 
standardized 
evaluation metrics for 
early detection
MacFarlane H, et 
al.
Combining voice and language 
features improves automated 
autism detection
2022
Integration of voice 
and language features 
for improved 
automated autism 
detection
Demonstrated 
improved accuracy in 
autism detection 
through the 
combination of voice 
and language features
Further exploration of 
multimodal 
approaches for 
enhanced autism 
detection

<!-- Book page 66 -->
66  Samuel Sandeep et al.﻿
predictions, enriched with LIME’s insights, contribute to a more trans-
parent and understandable autism classification process. This design not 
only improves the overall accuracy of predictions but also ensures that the 
decision-making process is interpretable, making it valuable in practical 
applications and fostering trust in the model’s outcomes.
5.3.1  Block diagram
Figure 5.1 represents the block diagram as follows:
5.3.2  Architecture
5.3.2.1  Introduction to LIME architecture
Local Interpretable Model-agnostic Explanations (LIME) serves as a pow-
erful tool for enhancing the interpretability of complex models, particularly 
when applied to sequence-based models like Long Short-Term Memory 
(LSTM). LIME is designed to provide insights into the decision boundar-
ies of black-box models by approximating their predictions with interpre-
table surrogate models. This becomes especially crucial in understanding 
the intricate temporal patterns captured by LSTM in tasks such as autism 
classification.
5.3.2.2  Perturbation and local surrogate model
LIME operates by perturbing individual instances within the sequence 
data and observing the resulting changes in predictions. In the context of 
Figure 5.1  Representing overall block diagram flow of X-AI with Ensemble LTSM model 
for autism classification.

<!-- Book page 67 -->
﻿An intuitive ensemble modelling with X-AI architecture  67
LSTM-based autism classification, sequential input instances undergo per-
turbations, simulating variations in the temporal patterns. These perturbed 
instances are then used to train local surrogate models, often simpler inter-
pretable models like linear regression. The surrogate model approximates 
the behaviour of the LSTM locally, capturing the relationship between the 
altered input sequences and the corresponding predictions.
5.3.2.3  Feature importance and interpretability
The coefficients of the trained surrogate model provide insights into the 
importance of different features within the sequence data for the specific 
prediction. In the case of LSTM, these features correspond to the temporal 
elements in the sequence. The interpretability derived from LIME’s analy-
sis allows practitioners to understand which aspects of the temporal pat-
terns significantly contribute to the LSTM’s decision. This not only aids in 
comprehending the underlying mechanisms of the LSTM model but also 
facilitates the communication of these insights to stakeholders, crucial for 
applications like autism classification where transparency is essential.
5.3.2.4  Integration into ensemble pipelines
LIME’s architecture is seamlessly integrated into ensemble pipelines that 
combine LSTM with other machine learning models. The ensemble lever-
ages the strengths of diverse models for comprehensive autism classification. 
LIME, operating at the local level, enhances the ensemble’s interpretability 
by providing granular insights into the predictions made by both LSTM 
and other models in the ensemble. The combination of LSTM, other ML 
models, and LIME’s interpretability enriches the ensemble’s decision-mak-
ing process, ensuring accurate and understandable predictions for autism 
classification tasks.
5.3.3  Algorithm
ALGORITHM1:
Input:
•	 Instance to be explained (x): A specific data instance for which we 
want to interpret the model’s prediction.
•	 Ensemble Model (F): The ensemble model for autism classification.
•	 Number of Perturbed Samples (N): The number of perturbed samples 
to be generated for local explanations.
•	 Similarity Metric (d): A distance metric to measure the similarity 
between instances.

<!-- Book page 68 -->
68  Samuel Sandeep et al.﻿
Output:
•	 Local Explanation (L): A simple, interpretable model that approxi-
mates the behavior of the ensemble model in the vicinity of the input 
instance.
Steps:
	
1.	Generate Perturbed Samples:
•	 For each feature, randomly sample from a distribution to generate 
perturbed instances around the original instance x.
	
x
x
where
D
i
i
i
i
’
~
O
1

	
Here, the D is represented as normal distribution which is centered around 
the value 0.
	
2.	Calculate the Proximity
•	 To calculate the similarity between the sample which are per-
turbed and orginal instances with metric d.
	
Wi
d x x
i
i
O
3 .
/
e
*
’
§ 2
	
•	 Where w and
i
σ are th e weights associated with each sample and 
while the other is bandwidth.
	
3.	Fit Ensemble Model
•	 Training and testing interprets a specific regression analysis indi-
cating how the ensemble processing of the design is represented 
with weights as mentioned below:
	
F
x
w F x
local
i
N
i
i
∑
. / O
. /
O
’
1
	
 
	
4.	Generate Local Explanation model with LIME
•	 Enable the Regression analysis depending on the correlational 
matrix indicated with better predictions and intuitive modelling.
	
E
x
min
L F
x
g x
m
g G
local
. / O
. /
. /
.
/
∑
∑

arg
,
1
	
	
whereGisinterpretationmodel 	
	
withLaslossfunction	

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


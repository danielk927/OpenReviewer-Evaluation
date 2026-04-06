# OpenReviewer Evaluation Methodology
fetch_papers.py was used to fetch the papers from OpenReview using OpenReview API. It randomly selected 40 papers each from NeurIPS, ICML, ICLR. The 40 papers are chosen via stratified sampling, with the 4 stratas being the acceptance ‘levels’ of the papers (Accept (oral), Accept (spotlight), Accept (poster), Reject).

Once 120 paper PDFs were all downloaded locally, it was then manually transferred to MIT Supercloud, where the [OpenReviewer]([url](https://github.com/maxidl/openreviewer?tab=readme-ov-file)) LLM was used to evaluate all the papers. The papers that were fetched can be found as papers_list.csv.

After all the reviews were generated with the system prompt, it was then compared to the original score it was given by actual reviewers. This was done through evaluate_reviews.py, where this python script used the OpenReview API to extract the actual reviewer scores from OpenReview, and also uses regex to pull scores from the reviews created from OpenReviewer. For reviewer scores from NeurIPS and ICML (which use a different scoring system than the system prompt), the reviewer’s scores were normalized for a fair comparison in the following method:

ICML (Raw -> Normalized): 

1 -> 1 

2 -> 3

3 -> 6

4 -> 8

5 -> 10

NeurIPS (Raw -> Normalized):

1 -> 1

2 -> 3

3 -> 5

4 -> 6

5 -> 8

6 -> 10

The script then compares the normalized reviewer scores with OpenReviewer scores and creates a scatter plot for data visualization. The result of this script can be found on results.csv.

Note: On the OpenReviewer GitHub, it mentions that its training data consisted of ICML and NeurIPS from 2022-2025. I pulled papers specifically only from NeurIPS, ICML and ICLR 2025, which might have some overlap with the training data. However, the OpenReviewer paper was published in Dec 2024 with its latest update in March 2025, so there should be minimal overlap in the papers it was trained on, assuming no further training was done after its publishing. 

Another note: Only 116 papers were actually evaluated, as 4 of the papers made OpenReviewer crash and bug out for unknown reasons.

# Results
<img width="1720" height="902" alt="charts" src="https://github.com/user-attachments/assets/1a94d981-58a0-4367-990e-ce4138648086" />
<img width="2697" height="914" alt="scatter_plot" src="https://github.com/user-attachments/assets/c0ca08e6-9df3-4ea0-be0e-8c5be6a401e7" />


There are 3 key findings about the OpenReviewer:

1)⁠ ⁠OpenReviewer systematically underrates high-quality papers and overrates low-quality ones.

OpenReviewer scores Accepted (Oral) 1.21 points too low on average, while for Reject scoring 0.61 points too high on average. Accepted (Poster) accuracy is nearly spot on from OpenReviewer. This is backed by the score distribution chart which shows that OpenReviewer clusters almost entirely around 6, while real scores spread more evenly between 6 and 8. Essentially, OpenReviewer lacks confidence to give extreme scores. 

2)⁠ ⁠It predicts ICLR the best, and NeurIPS the worst.

R-value drops from 0.449 → 0.387 → 0.301 across ICLR, ICML, NeurIPS.

3.) ⁠Subscore evaluations (soundness, presentation, contribution) are essentially unrelated with real reviewer subscores. 

soundness r=0.107, presentation r=0.055, contribution r=0.312. The r values are statistically insignificant.


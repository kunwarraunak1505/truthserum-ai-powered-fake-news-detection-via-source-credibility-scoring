# TruthSerum: AI-Powered Fake News Detection via Source Credibility Scoring

**Overview**

TruthSerum is a machine learning project aimed at combating the spread of fake news by focusing on source credibility.  Instead of solely analyzing individual news articles, TruthSerum assesses the trustworthiness of news sources themselves. This approach provides a more robust and scalable method for fake news detection, allowing for the identification of potentially misleading information from unreliable sources before it spreads widely. The model uses a combination of features to assign a credibility score to news sources, enhancing the accuracy of fake news identification.

**How to Run**

1. **Install Dependencies:**  Ensure you have Python 3.x installed. Navigate to the project's root directory in your terminal and install the required packages using pip:

   ```bash
   pip install -r requirements.txt
   ```

2. **Run the Main Script:** After installing dependencies, execute the main script:

   ```bash
   python main.py
   ```

**Example Output**

The script will output a list of news sources along with their associated credibility scores.  These scores will range from 0 to 1, where 1 represents the highest credibility and 0 represents the lowest.  The output may also include details on the features used to calculate the credibility score for each source (e.g., domain age, fact-checking history, social media engagement).  Further details on the specific output format can be found in the `output_format.txt` file.


**Further Information:**

* **Data:** Details on the dataset used to train the model can be found in the `data` directory.
* **Model:**  Information regarding the chosen machine learning model and its architecture is documented in the `model_details.md` file.
* **Contributing:** Contributions are welcome! Please see the `CONTRIBUTING.md` file for guidelines.
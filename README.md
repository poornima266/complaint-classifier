# Consumer Complaint Resolution Classifier

Predicts how a consumer finance complaint will be resolved, using the CFPB (Consumer Financial
Protection Bureau) public complaint database.

## What this is

The CFPB takes complaints that people file against banks, credit bureaus, debt collectors, and
other financial companies. Once a complaint goes in, the company responds and the case gets
closed under one of a few outcomes, like "closed with monetary relief," "closed with
non-monetary relief," or "closed with an explanation." I wanted to know if you can predict that
outcome ahead of time, using only the details attached to the complaint.

## Why I built this

I wanted a data science project that used real, messy public data instead of a tidy tutorial
dataset where all the hard parts are already done for you. The CFPB database fit perfectly. It's
huge, it's open, and it's about something that matters, which is how ordinary people
get treated when they have a problem with a bank or a credit bureau.

The specific thing I kept wondering was whether these outcomes are consistent or basically a
toss-up. If two people file similar complaints, do they tend to get similar results, or does it
come down to luck and which company happens to be on the other end? That felt like a question
worth putting to the data rather than guessing at.

## The data

I collected 1,000 recent complaints directly from the CFPB API, limiting the request to
complaints that included a written consumer narrative. After cleaning, 990 complaints remained.

The columns I used as inputs were the product, the sub-product, the issue, the sub-issue, the
channel the complaint was submitted through, the consumer's state, and the company named in the
complaint. The column I tried to predict was the company's response, meaning the type of
resolution.

The first thing I noticed is how lopsided it is. Credit reporting complaints made up roughly
86 percent of the sample. This is not a quirk of my data. Credit reporting consistently
dominates CFPB complaints nationally, so the imbalance is an accurate reflection of reality
rather than a sampling problem.

## Picking something worth predicting

That imbalance ruled out a few obvious ideas. Predicting the product would be pointless, since a
model could guess "credit reporting" every time and look right 86 percent of the time without
learning anything. Predicting whether the company replied on time was no better, because almost
everything (995 out of 1,000) was answered on time.

The resolution type turned out to be the good one. The two most common outcomes were basically
tied:

- Closed with non-monetary relief: 499
- Closed with explanation: 491

I dropped the handful of rare outcomes and kept these two. The even split is what makes it
useful, because a model that just guesses one side lands around 50 percent. So anything well
above 50 means the model is actually learning.

## How I built it

I cleaned the data first, dropping two columns that were almost entirely empty (tags and
company public response) and removing the rare outcome rows. Then I one-hot encoded the
category columns, which turns each category into its own yes or no column instead of giving them
numbers that would imply a fake ranking. That blew the seven columns up into a few hundred
numeric ones.

From there I trained a logistic regression model with scikit-learn, using 80 percent of the
data to train and holding back 20 percent to test on. I went with logistic regression because
it's simple, it doesn't overfit as easily on a smallish dataset, and you can read its weights
directly to see why it makes the calls it does.

## Results

| Model | Test accuracy |
|-------|---------------|
| Always guess the majority class | about 50% |
| Logistic regression, no company | 58.1% |
| Logistic regression, with company | 73.7% |

Without the company field, the model only hit 58.1 percent. The confusion matrix showed it was
doing okay on complaints that ended in non-monetary relief but basically guessing on the ones
closed with an explanation.

Adding the company changed everything and pushed it to 73.7 percent, a jump of about 16 points
from that one field. To make sure it wasn't just memorizing, I checked its accuracy on the
training data (77.9 percent) against the test data (73.7 percent). The gap is small, so the
model is picking up real patterns, not just remembering the examples it saw.

## What I found

The company was by far the biggest signal, and the three major credit bureaus don't act the
same way at all. TransUnion and Equifax both pointed strongly toward non-monetary relief, while
Experian pointed toward closing with an explanation. So how a complaint gets resolved comes down
more to who's handling it than to what the complaint is about. Each company has its own habits,
and once the model knows the company, it can lean on them.

## Challenges

The biggest challenge was the data itself. I originally wanted to work with the actual text
people wrote in their complaints and build a text classifier. It turned out the CFPB's website
download quietly leaves the narrative column out, so after exporting a file and finding no text
in it, I switched to pulling from their API instead. The first API pull timed out because I
asked for too many narratives at once, so I dropped the batch size down. Then, even with the
right settings, the API didn't hand back the narrative text at all through that endpoint. At
that point I made the call to drop the text idea entirely and rebuild the project around the
structured fields, which is what it is now.

The other challenge was figuring out what was even worth predicting. My first few ideas looked
fine until I actually counted the values and saw how skewed they were. That pushed me to explore
the data properly before modeling, instead of assuming.

## Limitations

It only uses the category fields, not the complaint text, which probably holds more signal. Some
companies only show up a few times, so their weights aren't very trustworthy. The data is one
recent snapshot and mostly credit reporting, so it might not hold up for other time periods or
products. And 74 percent is decent, not reliable. It's a tendency, not a promise.

## Where it could go next

The obvious next step is to bring in the narratives and do real natural language processing, so
the model learns from what people wrote instead of just category labels. I'd also like to try
stronger models like a random forest, check the results with cross-validation instead of one
split, and pull a bigger, more balanced sample to see if the company effect holds outside of
credit reporting.

## Tech stack

Python, pandas, scikit-learn, matplotlib, and Jupyter Notebook.

## Running it

```bash
python -m venv venv
venv\Scripts\activate
pip install pandas matplotlib seaborn scikit-learn jupyter ipykernel
```

On Mac or Linux, use `source venv/bin/activate` instead. Then open `analysis.ipynb` and run the
cells top to bottom. It pulls the data from the CFPB API, cleans it, trains the model, and
prints the results.
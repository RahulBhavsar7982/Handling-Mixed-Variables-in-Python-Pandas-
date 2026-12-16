# Handling Mixed Variables in Python (Pandas)

A hands-on Jupyter notebook that shows how to deal with **mixed variables**: columns that contain both numbers and text in the same field, such as Titanic `Cabin` values like `C85` or ticket numbers like `STON/O2. 3101282`. The notebook splits each one into a clean numeric part and a categorical part.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Cleaning-150458)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626)

---

## Overview

Machine learning models cannot use a column that mixes numbers and letters. A value like `C85` hides two pieces of information: the **deck letter** (`C`) and the **cabin number** (`85`). If you treat the whole column as plain text, you lose the numeric part. If you force it to numbers, you lose the letters.

The fix is **feature extraction**: split the column into two new columns, one numeric and one categorical, so each can be handled the right way afterwards.

## The Three Mixed Columns

| Column | Example values | Numeric part | Categorical part |
| ------ | -------------- | ------------ | ---------------- |
| `number` | `5`, `3`, `6`, `A` | the digit (1 to 6) | the letter `A` |
| `Cabin` | `C85`, `E46`, `C23 C25 C27` | `85`, `46`, `23` | deck letter: `C`, `E`, `C` |
| `Ticket` | `A/5 21171`, `PC 17599`, `113803` | `21171`, `17599`, `113803` | prefix: `A/5`, `PC`, none |

The dataset has the columns `Cabin`, `Ticket`, `number` (how many passengers the person travelled with, where the letter `A` is also a value) and `Survived`.

## What the Notebook Covers

1. **Loading and inspecting the data:** `head()`, and `unique()` to spot the mixed values (`number` holds 1 to 6 and the letter `A`; `Ticket` has 681 unique values).
2. **Visualising `number`:** a bar chart of how many passengers travel with others.
3. **Splitting `number`:**
   - Numeric part with `pd.to_numeric(..., errors='coerce')`, which turns letters into missing values
   - Categorical part with `np.where`, keeping the value only where the numeric conversion failed
4. **Splitting `Cabin`:**
   - Number with `str.extract(r'(\d+)')`
   - Deck letter with `str[0]`
   - A bar chart of the deck letters
5. **Splitting `Ticket`:**
   - Number: the last word of the ticket, converted with `pd.to_numeric`
   - Prefix: the first word, kept only if it is not a number

## Techniques Used

| Task | Method |
| ---- | ------ |
| Convert text to numbers, letters become NaN | `pd.to_numeric(col, errors='coerce')` |
| Keep the text where the number is missing | `np.where(condition, col, np.nan)` |
| Pull digits out of a string | `str.extract(r'(\d+)')` |
| Take the first character | `str[0]` |
| Take the first or last word | `apply(lambda s: s.split()[0])` / `[-1]` |

## Key Takeaways

- A **mixed variable** holds numbers and text in one column, so it must be split before modelling.
- Splitting keeps **both** pieces of information instead of throwing one away.
- `errors='coerce'` is the key trick: anything that isn't a number becomes `NaN`, which makes it easy to separate the two parts.
- Because the split uses fixed rules (not values learned from the data), it **does not cause data leakage**, and it can be applied before the train/test split.
- Real data is messy: a cabin can hold several values (`C23 C25 C27`), and ticket prefixes can be written in different ways (`A/5`, `A/5.`, `A./5.`).

## Tech Stack

- Python
- NumPy
- Pandas
- Matplotlib

## Project Structure

```
.
├── Day33-Handling-Mixed-Variables.ipynb   # Main notebook
├── titanic.csv                            # Dataset
└── README.md
```

## Getting Started

1. **Clone the repository**
   ```bash
   git clone https://github.com/RahulBhavsar7982/<your-repo-name>.git
   cd <your-repo-name>
   ```

2. **Install the dependencies**
   ```bash
   pip install numpy pandas matplotlib jupyter
   ```

3. **Launch the notebook**
   ```bash
   jupyter notebook Day33-Handling-Mixed-Variables.ipynb
   ```

> **Note:** Make sure `titanic.csv` is in the same folder as the notebook.

## Example

```python
# Cabin: 'C85' -> deck letter 'C' and number 85
df['cabin_cat'] = df['Cabin'].str[0]
df['cabin_num'] = pd.to_numeric(df['Cabin'].str.extract(r'(\d+)')[0])

# Ticket: 'A/5 21171' -> prefix 'A/5' and number 21171
df['ticket_num'] = pd.to_numeric(df['Ticket'].apply(lambda s: s.split()[-1]), errors='coerce')
df['ticket_cat'] = df['Ticket'].apply(lambda s: s.split()[0])
df['ticket_cat'] = df['ticket_cat'].where(~df['ticket_cat'].str.isdigit())
```

## Author

**Rahul Bhavsar**
B.Sc. Computer Science student | Aspiring Data Scientist
GitHub: [@RahulBhavsar7982](https://github.com/RahulBhavsar7982)

## Next Steps

- Clean the ticket prefixes (make them uppercase and remove dots and slashes so `A/5` and `A./5.` match)
- Encode the new categorical columns and test whether they help predict `Survived`
- Combine all the steps in a `FunctionTransformer` inside a `Pipeline`

---

If you found this useful, consider giving the repo a star.

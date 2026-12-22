from pathlib import Path
import joblib
import pandas as pd
import numpy as np
import shap
from flask import Flask, render_template, request

app = Flask(__name__)
model, threshold = joblib.load(Path(__file__).with_name('model.joblib'))
fields = model.feature_names_in_
limits = [(18, 100), (-1000000, 1000000), (1, 31), (1, 100), (-1, 5000), (0, 100)]
options = dict(zip(fields[len(limits):], model[0].named_transformers_['cat'].categories_))
labels = ['Возраст', 'Баланс, €', 'День', 'Номер звонка', 'Дней с контакта', 'Прошлых контактов',
          'Месяц', 'Канал', 'Ипотека', 'Прошлый исход', 'Профессия']
example = [36, 2843, 12, 1, 182, 1, 'may', 'cellular', 'no', 'success', 'management']
explainer = shap.TreeExplainer(model[-1])
groups = list(fields[:len(limits)])
for col, values in options.items():
    groups.extend([col] * len(values))

def check(values):
    row = dict(zip(fields, values))
    for col, (low, high) in zip(fields, limits):
        text = str(row[col]).strip()
        if not text or len(text) > 12 or not text.lstrip('-').isascii() or not text.removeprefix('-').isdigit():
            raise ValueError(f'{col} — введите целое число')
        row[col] = int(text)
        if not low <= row[col] <= high:
            raise ValueError(f'{col} — допустимо от {low} до {high}')
    if any(row[c] not in choices for c, choices in options.items()):
        raise ValueError('Выберите значения из списка')
    if row['day'] > dict(feb=29, apr=30, jun=30, sep=30, nov=30).get(row['month'], 31):
        raise ValueError('Проверьте день месяца')
    if not ((row['previous'] == 0 and row['pdays'] == -1 and row['poutcome'] == 'unknown') or
            (row['previous'] > 0 and row['pdays'] > 0 and row['poutcome'] != 'unknown')):
        raise ValueError('Без истории укажите 0 контактов, −1 день и unknown. Иначе заполните историю.')
    x = pd.DataFrame([row])
    p = model.predict_proba(x)[0, 1]
    result = explainer(model[0].transform(x))
    weights = pd.Series(result.values[0, :, 1], index=groups).groupby(level=0).sum()
    assert np.isclose(result.base_values[0, 1] + weights.sum(), p, atol=1e-5)
    return p, weights.sort_values(key=abs, ascending=False)

@app.route('/', methods=['GET', 'POST'])
def home():
    values = example
    answer = error = None
    if request.method == 'POST':
        values = [request.form.get(c, '') for c in fields]
        try:
            answer = check(values)
        except ValueError as exc:
            error = str(exc)
    return render_template('form.html', inputs=zip(fields, labels, values), options=options,
                           answer=answer, error=error, t=threshold)

if __name__ == '__main__':
    app.run(port=5018)

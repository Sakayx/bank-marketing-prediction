from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix, ConfusionMatrixDisplay,
                             precision_recall_fscore_support, roc_auc_score, average_precision_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).parent
SEED, FN, FP = 42, 5, 1
NUM = 'age balance day campaign pdays previous'.split()
CAT = 'month contact housing poutcome job'.split()
df = pd.read_csv(ROOT / 'bank_operations.csv', sep=';')
print(df.shape, df.dtypes, df.isna().sum(), df.duplicated().sum(), df.y.value_counts())
X = df[NUM + CAT]
y = (df.y == 'yes').astype(int)
assert not X.duplicated().any() and not X.isna().any().any()
dev, test, yd, yt = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
train, val, ytr, yv = train_test_split(dev, yd, test_size=0.25, stratify=yd, random_state=SEED)
assert pd.concat([train, val, test]).index.is_unique
print(len(train), len(val), len(test))

# исследование обучающей части
def save(name):
    plt.tight_layout()
    plt.savefig(ROOT / f'{name}.png', dpi=180)
    plt.close()

ytr.value_counts().plot.bar(rot=0, title='Ответ на предложение', xlabel='Класс', ylabel='Клиенты')
save('classes')
rates = pd.crosstab(train.poutcome, ytr, normalize='columns') * 100
rates.plot.bar(rot=0, title='Результат прошлой кампании', xlabel='Исход', ylabel='Доля внутри класса, %')
save('history')
plt.figure(figsize=(7, 4))
plt.imshow(train[NUM].corr(), cmap='RdBu_r', vmin=-1, vmax=1)
plt.xticks(range(len(NUM)), NUM)
plt.yticks(range(len(NUM)), NUM)
plt.title('Корреляции числовых признаков')
plt.colorbar(label='Коэффициент Пирсона')
save('corr')

# сравнение на валидации
prep = ColumnTransformer([('num', StandardScaler(), NUM),
                          ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CAT)])
forest = RandomForestClassifier(n_estimators=150, random_state=SEED)
models = {'LogReg': LogisticRegression(max_iter=2000, random_state=SEED), 'RF': forest,
          'depth': clone(forest).set_params(max_depth=8),
          'leaf': clone(forest).set_params(min_samples_leaf=5),
          'trees': clone(forest).set_params(n_estimators=300)}
scores = {}
fitted = {}

def metrics(actual, prob, threshold=0.5):
    pred = prob >= threshold
    _, fp, fn, _ = confusion_matrix(actual, pred).ravel()
    p, r, f, _ = precision_recall_fscore_support(actual, pred, average='binary', zero_division=0)
    return p, r, f, roc_auc_score(actual, prob), average_precision_score(actual, prob), FN*fn + FP*fp

for name, model in models.items():
    fitted[name] = make_pipeline(clone(prep), model).fit(train, ytr)
    scores[name] = metrics(yv, fitted[name].predict_proba(val)[:, 1])
table = pd.DataFrame.from_dict(scores, orient='index', columns=['Precision', 'Recall', 'F1', 'ROC', 'AP', 'Cost'])
print(table.round(4))
best = table.AP.idxmax()
selected = fitted[best]
print(best)

# влияние весов при дисбалансе
weighted = clone(fitted['LogReg']).set_params(logisticregression__class_weight='balanced')
weighted.fit(train, ytr)
print('balanced', metrics(yv, weighted.predict_proba(val)[:, 1]))

# цена пропуска в пять раз выше цены лишнего звонка
prob = selected.predict_proba(val)[:, 1]
costs = pd.Series({t: metrics(yv, prob, t)[-1] for t in np.arange(1, 100) / 100})
threshold = costs.idxmin()
print('val', threshold, metrics(yv, prob, threshold))
costs.plot(title='Стоимость ошибок на валидации', xlabel='Порог', ylabel='Условные единицы')
plt.scatter(threshold, costs.min(), color='red', label=f'Минимум при {threshold:.2f}')
plt.legend()
save('cost')

def score(model, x, actual):
    return metrics(actual, model.predict_proba(x)[:, 1], threshold)[2]

imp = permutation_importance(selected, val, yv, scoring=score, n_repeats=3, random_state=SEED)
importance = pd.Series(imp.importances_mean, index=X.columns).nlargest(10)
print(importance)
importance.sort_values().plot.barh(title='Важность на валидации', xlabel='Снижение F1', ylabel='Признак')
save('importance')

# переобучение и однократная оценка
final = clone(selected).fit(dev, yd)
path = ROOT / 'model.joblib'
joblib.dump((final, threshold), path, compress=3)
loaded, limit = joblib.load(path)
assert limit == threshold and np.array_equal(loaded.predict(dev.head()), final.predict(dev.head()))
prob = final.predict_proba(test)[:, 1]
pred = (prob >= threshold).astype(int)
assert len(pred) == len(yt) > 0 and set(pred) <= set(yd)
print('test', metrics(yt, prob, threshold))
print(classification_report(yt, pred, digits=4), confusion_matrix(yt, pred))
errors = test.assign(actual=yt, predicted=pred, probability=prob).loc[yt != pred]
print(errors.head().to_string())
ConfusionMatrixDisplay.from_predictions(yt, pred, cmap='Blues', colorbar=False)
plt.title('Ответ клиента на тесте')
plt.xlabel('Прогноз')
plt.ylabel('Факт')
save('matrix')

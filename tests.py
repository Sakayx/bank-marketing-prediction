from app import app, example, fields, check, threshold
import pandas as pd

cases = [
    ('обычный', {}), ('обычный', {'age': 47}), ('обычный', {'balance': -300}),
    ('обычный', {'month': 'oct'}), ('обычный', {'housing': 'yes'}),
    ('сложный', {'balance': 1000000}), ('сложный', {'age': 18}),
    ('сложный', {'previous': 0, 'pdays': -1, 'poutcome': 'unknown'}),
    ('ошибка', {'age': ''}), ('ошибка', {'balance': 'abc'}),
    ('ошибка', {'day': 'NaN'}), ('ошибка', {'campaign': '9'*20}),
    ('ошибка', {'pdays': -1}), ('ошибка', {'day': 31, 'month': 'apr'})
]
client = app.test_client()
rows = []
for kind, change in cases:
    row = dict(zip(fields, example)) | change
    response = client.post('/', data=row)
    text = response.get_data(as_text=True)
    assert response.status_code == 200 and ('<strong>' in text) == (kind == 'ошибка')
    result = 'отклонён'
    if kind != 'ошибка':
        p, w = check(list(row.values()))
        assert 0 <= p <= 1 and f'{100*p:.1f}%' in text and 'SHAP' in text
        assert ('Приоритетный контакт' in text) == (p >= threshold)
        result = f'{100*p:.1f}%'
    rows.append([kind, str(change), result, 'OK'])
print(pd.DataFrame(rows, columns=['тип', 'изменение', 'ответ', 'статус']).to_string())

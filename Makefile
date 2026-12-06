PYTHON ?= python

.PHONY: install run test eval app clean

install:
	$(PYTHON) -m pip install -r requirements.txt

run: install
	$(PYTHON) -m assemblylens demo --data data --out outputs

test:
	$(PYTHON) -m pytest -v

eval:
	$(PYTHON) -m eval.synthetic_eval

app:
	$(PYTHON) -m streamlit run app.py

clean:
	rm -rf outputs .pytest_cache

.PHONY: install run test package-windows package-macos clean

install:
	pip install -r requirements.txt

run:
	python main.py

test:
	pytest tests/

package-windows:
	pyinstaller --name "OptiCursor" --windowed --onefile main.py

package-macos:
	pyinstaller --name "OptiCursor" --windowed --onefile main.py

clean:
	rm -rf build/ dist/ *.spec __pycache__/ core/__pycache__/ ui/__pycache__/ utils/__pycache__/ tests/__pycache__/

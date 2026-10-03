.PHONY: verify

verify:
	./conda_env/python.exe -m orvis.verify.runner --phase $(phase)

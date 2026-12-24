trainFile := train.c mathUtil.c fileUtil.c
testFile := validate.c mathUtil.c fileUtil.c
deployFile := deploy.c mathUtil.c fileUtil.c

train: ${trainFile}
	@${CC} ${trainFile} -o ./executableFiles/train.exe -lm -g
	@./executableFiles/train.exe

test: ${testFile}
	@${CC} ${testFile} -o ./executableFiles/test.exe -lm -g
	@./executableFiles/test.exe

deploy: ${deployFile}
	@${CC} ${deployFile} -o ./executableFiles/deploy.exe -lm -g
	@./executableFiles/deploy.exe

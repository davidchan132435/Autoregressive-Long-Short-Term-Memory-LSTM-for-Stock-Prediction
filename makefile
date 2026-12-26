trainFile := src/train.c src/mathUtil.c src/fileUtil.c src/main.c src/validate.c

train: ${trainFile}
	${CC} ${trainFile} -o ./lstm.exe -lm -g

clean:
	rm ./lstm.exe
trainFile := train.c mathUtil.c fileUtil.c main.c validate.c

train: ${trainFile}
	${CC} ${trainFile} -o ./lstm.exe -lm -g

clean:
	rm ./lstm.exe
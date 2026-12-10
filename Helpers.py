from nltk.tokenize import word_tokenize
import json
from sklearn.model_selection import train_test_split


# turns string into n-gram
def n_gram_maker(text, n):
    words = word_tokenize(text)
    n_gram_list = []
    for i in range(len(words)):
        n_gram = []
        for j in range(i, i + n):
            if j < len(words):
                n_gram.append(words[j])
        n_gram_list.append(n_gram)
    return n_gram_list


def split_training_test():
    id_list = []
    for i in range(97, 115):
        if i < 100:
            censored_path = "data/censored/0" + str(i) + "_speeches_party_map.json"
        else:
            censored_path = "data/censored/" + str(i) + "_speeches_party_map.json"

        with open(censored_path, "r") as file:
            data = json.load(file)
        for speech in data:
            id_list.append(speech["speech_ID"])
    training_list, testing_list = train_test_split(id_list, test_size=0.2)
    print("size of training data: " + str(len(training_list)) + ", size of testing data: " + str(len(testing_list)))
    with open("training_ids.txt", "w") as file:
        for id_num in training_list:
            file.write(id_num + "\n")

    with open("testing_ids.txt", "w") as file:
        for id_num in testing_list:
            file.write(id_num + "\n")


# counts tokens by party and saves them into files and also calculates some basic stats.
def word_count_party(start_file_num, end_file_num):
    word_count_demo = {}
    word_count_rep = {}
    word_count_all = {}
    speech_count_demo = 0
    speech_count_rep = 0
    for i in range(start_file_num, end_file_num + 1):
        print("counting: " + str(i))
        if i < 100:
            cleaned_path = "data/cleaned/0" + str(i) + "_speeches_party_map.json"
        else:
            cleaned_path = "data/cleaned/" + str(i) + "_speeches_party_map.json"
        with open(cleaned_path, "r") as file:
            data = json.load(file)
            for speech in data:
                if speech["speaker_party"] == "R":
                    speech_count_rep += 1
                elif speech["speaker_party"] == "D":
                    speech_count_demo += 1
                tokens = word_tokenize(speech["text"].lower())
                for token in tokens:
                    if token in word_count_all:
                        word_count_all[token] += 1
                    else:
                        word_count_all[token] = 1
                    if speech["speaker_party"] == "R":
                            if token in word_count_rep:
                                word_count_rep[token] += 1
                            else:
                                word_count_rep[token] = 1
                    elif speech["speaker_party"] == "D":
                            if token in word_count_demo:
                                word_count_demo[token] += 1
                            else:
                                word_count_demo[token] = 1
    # sums up the total token counts
    total_tokens_demo = sum(word_count_demo.values())
    total_tokens_rep = sum(word_count_rep.values())
    total_tokens = total_tokens_demo + total_tokens_rep

    percent_tokens_rep = total_tokens_rep / total_tokens * 100
    percent_tokens_demo = total_tokens_demo / total_tokens * 100

    with open("wordCountDemo.txt", "a") as demo_file:
        demo_file.write("total amount of tokens of democrats: " + str(total_tokens_demo) + "\n")
        demo_file.write("percentage of total tokens: " + str(percent_tokens_demo) + "\n")
        sorted_word_count = sorted(word_count_demo.items(), key=lambda x: x[1], reverse=True)
        demo_file.write(json.dumps(sorted_word_count))

    with open("wordCountRep.txt", "a") as rep_file:
        rep_file.write("total amount of tokens of republicans: " + str(total_tokens_rep) + "\n")
        rep_file.write("percentage of total tokens: " + str(percent_tokens_rep) + "\n")
        sorted_word_count = sorted(word_count_rep.items(), key=lambda x: x[1], reverse=True)
        rep_file.write(json.dumps(sorted_word_count))

    word_count_delta = {}  # calculates how much more often each token is in the democrat speeches. negative values mean a token is more common in republican speeches.
    for word in word_count_all:
        if word in word_count_rep.values():
            word_count_delta[word] = word_count_all[word] - word_count_rep[word]

    with open("wordCountDelta.txt", "w") as delta_file:
        sorted_deltas = sorted(word_count_all.items(), key=lambda x: x[1], reverse=True)
        delta_file.write(json.dumps(sorted_deltas))

    with open("speech_count.txt", "w") as speech_count:
        speech_count.write("total amount of democrat speeches: " + str(
            speech_count_demo) + "\n" + "total amount of republican speeches: " + str(speech_count_rep) + "\n")


if __name__ == '__main__':
    word_count_party(97, 114)
    split_training_test()
from nltk.tokenize import word_tokenize
import json

# counts tokens by party and saves them into files and also calculates some basic stats.
def word_count_party(start_file_num, end_file_num):
    word_count_demo = {}
    word_count_rep = {}
    word_count_all = {}
    speech_count_demo = 0
    speech_count_rep = 0
    for i in range(start_file_num, end_file_num + 1):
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
                if token in word_count_all:
                    word_count_all[token] += 1
                else:
                    word_count_all[token] = 1
                if speech["speaker_party"] == "R":
                    for token in tokens:
                        if token in word_count_rep:
                            word_count_rep[token] += 1
                        else:
                            word_count_rep[token] = 1
                elif speech["speaker_party"] == "D":
                    for token in tokens:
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
        demo_file.write("total amount of tokens: of democrats" + str(total_tokens_demo) + "\n")
        demo_file.write("percentage of total tokens: " + str(percent_tokens_demo) + "\n")
        sorted_word_count = sorted(word_count_demo.items(), key=lambda x: x[1], reverse=True)
        demo_file.write(json.dumps(sorted_word_count))

    with open("wordCountRep.txt", "a") as rep_file:
        demo_file.write("total amount of tokens of republicans: " + str(total_tokens_rep) + "\n")
        demo_file.write("percentage of total tokens: " + str(percent_tokens_rep) + "\n")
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

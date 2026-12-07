import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


QUESTIONS = {
    "purchase_rate": (
        "What share of sessions ended in a purchase?",
        "What percentage of visits bought something?",
        "How many purchases were there in the dataset?",
        "What is the overall conversion rate?",
        "How many sessions in our data resulted in a sale?",
    ),
    "visitors": (
        "How do new and returning visitors compare?",
        "Do first-time shoppers buy more often than repeat visitors?",
        "What is the conversion rate by visitor type?",
    ),
    "segments": (
        "Which segment had the highest purchase rate?",
        "Which browsing group bought most often?",
        "Which K-Means cluster had the best conversion?",
    ),
    "performance": (
        "How well did the final model perform on the test set?",
        "What are the random forest precision, recall, F1, ROC-AUC and PR-AUC?",
        "How accurate is the classifier on held-out sessions?",
        "What was the false alarm rate and accuracy?",
    ),
    "session": (
        "What did the model predict for my session?",
        "What is the purchase probability of my last prediction?",
        "Which segment did my scored session get?",
    ),
    "recommendation": (
        "What should the shop investigate based on page value?",
        "Which feature matters most and what should we test?",
        "What is your recommendation from the feature importance results?",
    ),
}

SCENARIOS = {
    "Edit inputs": {},
    "Set page value to 30": {"PageValues": 30.0},
    "Use 45 product pages and 1,700 seconds": {
        "ProductRelated": 45, "ProductRelated_Duration": 1700.0,
    },
    "Set bounce rate to 0.05 and exit rate to 0.08": {
        "BounceRates": 0.05, "ExitRates": 0.08,
    },
}

SIMULATION_LABELS = {
    "PageValues": "Page value",
    "ProductRelated": "Product pages",
    "ProductRelated_Duration": "Product time (seconds)",
    "BounceRates": "Bounce rate",
    "ExitRates": "Exit rate",
}


def question_index():
    topics = [topic for topic, phrases in QUESTIONS.items() for phrase in phrases]
    phrases = [phrase for samples in QUESTIONS.values() for phrase in samples]
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    return vectorizer, vectorizer.fit_transform(phrases), topics


def answer_question(question, index, data, info, session):
    vectorizer, examples, topics = index
    similarities = cosine_similarity(vectorizer.transform([question]), examples)[0]
    scores = {topic: 0.0 for topic in QUESTIONS}
    for topic, similarity in zip(topics, similarities):
        scores[topic] = max(scores[topic], similarity)
    first, second = sorted(scores, key=scores.get, reverse=True)[:2]
    tokenize = vectorizer.build_tokenizer()
    ignore = vectorizer.get_stop_words() | {"please", "tell", "explain"}
    words = set(tokenize(question.lower())) - ignore
    topic_words = set(tokenize(" ".join(QUESTIONS[first]).lower()))
    if scores[first] < 0.32 or scores[first] - scores[second] < 0.06 or words - topic_words:
        return None, "I could not match that question to the project results. Try one of the examples.", None

    answer, source = project_answer(first, data, info, session)
    return QUESTIONS[first][0], answer, source


def project_answer(topic, data, info, session):
    segments = info["segments"]
    if topic == "purchase_rate":
        purchases = int(data["Revenue"].sum())
        return (
            f"{purchases:,} of {len(data):,} sessions ended in a purchase ({purchases / len(data):.2%}).",
            "UCI dataset after removing exact duplicates.",
        )
    if topic == "visitors":
        groups = data.groupby("VisitorType")["Revenue"].agg(["sum", "count", "mean"])
        new, returning = groups.loc["New_Visitor"], groups.loc["Returning_Visitor"]
        return (
            f"New visitors bought in {int(new['sum']):,} of {int(new['count']):,} sessions "
            f"({new['mean']:.2%}). Returning visitors bought in {int(returning['sum']):,} of "
            f"{int(returning['count']):,} sessions ({returning['mean']:.2%}).",
            "UCI dataset after removing exact duplicates, grouped by VisitorType.",
        )
    if topic == "segments":
        highest = max(segments["conversion"], key=segments["conversion"].get)
        return (
            f"The {segments['names'][highest]} group had the highest training purchase rate, "
            f"{segments['conversion'][highest]:.2%} across {segments['sessions'][highest]:,} sessions.",
            "Saved K-Means training profiles in models/model_info.json.",
        )
    if topic == "performance":
        threshold = info["threshold"]
        name = f"{info['final_model']} (tuned) @ {round(threshold, 3)}"
        metrics = info["test_metrics"][name]
        return (
            f"On the held-out test set, the tuned {info['final_model']} had ROC-AUC "
            f"{metrics['roc_auc']:.3f} and PR-AUC {metrics['pr_auc']:.3f}. At the saved "
            f"threshold of {threshold:.2%}, precision was {metrics['precision']:.3f}, "
            f"recall {metrics['recall']:.3f}, F1 {metrics['f1']:.3f}, accuracy "
            f"{metrics['accuracy']:.3f} and the false alarm rate {metrics['false_alarm_rate']:.3f}.",
            "Saved test metrics in models/model_info.json.",
        )
    if topic == "session":
        if session is None:
            return "Score a session in Predict a session first, then ask again.", None
        probability, segment = session["probability"], session["segment"]
        decision = "likely to buy" if probability >= info["threshold"] else "unlikely to buy"
        return (
            f"The last session scored {probability:.2%} and was classified as {decision}. "
            f"K-Means assigned it to {segments['names'][segment]}.",
            "Saved purchase and K-Means pipelines applied to your last submitted session.",
        )
    importance = info["permutation_importance"]
    feature = max(importance, key=importance.get)
    return (
        f"Shuffling {feature} lowered test PR-AUC by {importance[feature]:.3f}, the largest drop. "
        "Page value can reflect transactions, so we would test an early-session model without it "
        "on later sessions before using predictions to decide when to offer shoppers help.",
        "Saved test-set permutation importance and notebook sections 9 and 14.",
    )


def score_scenario(original, changes, predict, info):
    modified = original.assign(**changes)
    probabilities, clusters = predict(pd.concat([original, modified], ignore_index=True))
    names = info["segments"]["names"]
    threshold = info["threshold"]
    return pd.DataFrame({
        "Session": ["Original", "Modified"],
        "Purchase probability": probabilities,
        "Decision": ["Likely to buy" if p >= threshold else "Unlikely to buy" for p in probabilities],
        "Segment": [names[str(cluster)] for cluster in clusters],
    })

def engineer_features(train_data, test_data):

    import pandas as pd  

    # Combine for consistent processing
    full_data = pd.concat([train_data, test_data], axis=0)

    # -------------------------
    # Family Features
    # -------------------------
    full_data["FamilySize"] = full_data["SibSp"] + full_data["Parch"] + 1
    full_data["IsAlone"] = (full_data["FamilySize"] == 1).astype(int)

    # -------------------------
    # Interaction Features
    # -------------------------
    full_data["AgeClass"] = full_data["Age"] * full_data["Pclass"]
    full_data["FareClass"] = full_data["Fare"] * full_data["Pclass"]

    # -------------------------
    # Fare Per Person
    # -------------------------
    full_data["FarePerPerson"] = full_data["Fare"] / full_data["FamilySize"]

    # -------------------------
    # Title Extraction
    # -------------------------
    full_data["Title"] = full_data["Name"].str.extract(" ([A-Za-z]+)\.", expand=False)

    full_data["Title"] = full_data["Title"].replace(
        ["Lady","Countess","Capt","Col","Don","Dr","Major","Rev","Sir","Jonkheer","Dona"],
        "Rare"
    )

    full_data["Title"] = full_data["Title"].replace({
        "Mlle": "Miss",
        "Ms": "Miss",
        "Mme": "Mrs"
    })

    full_data["Title"] = full_data["Title"].map({
        "Mr":1,
        "Miss":2,
        "Mrs":3,
        "Master":4,
        "Rare":5
    }).fillna(0)

    # -------------------------
    # Age Groups
    # -------------------------
    full_data["AgeGroup"] = pd.cut(
        full_data["Age"],
        bins=[0,12,18,35,60,100],
        labels=[0,1,2,3,4]
    )

    full_data["AgeGroup"] = full_data["AgeGroup"].astype(float)

    # -------------------------
    # Split back to train/test
    # -------------------------
    train_data = full_data.iloc[:len(train_data)]
    test_data = full_data.iloc[len(train_data):]

    return train_data, test_data
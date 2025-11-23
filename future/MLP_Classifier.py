# include important libraries
import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.neighbors import KNeighborsClassifier


def visualize3D(X, y):
    from mpl_toolkits.mplot3d import Axes3D
    fig = plt.figure(1, figsize=(20, 15))
    ax = Axes3D(fig, elev=48, azim=134)
    ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=y,
               cmap=plt.cm.Set1, edgecolor='k', s=X[:, 3] * 50)

    for name, label in [('Virginica', 0), ('Setosa', 1), ('Versicolour', 2)]:
        ax.text3D(X[y == label, 0].mean(),
                  X[y == label, 1].mean(),
                  X[y == label, 2].mean(), name,
                  horizontalalignment='center',
                  bbox=dict(alpha=.5, edgecolor='w', facecolor='w'), size=25)

    ax.set_title("3D visualization", fontsize=40)
    ax.set_xlabel("Sepal Length [cm]", fontsize=25)
    ax.w_xaxis.set_ticklabels([])
    ax.set_ylabel("Sepal Width [cm]", fontsize=25)
    ax.w_yaxis.set_ticklabels([])
    ax.set_zlabel("Petal Length [cm]", fontsize=25)
    ax.w_zaxis.set_ticklabels([])

    plt.show()


def train(X_train, X_test, y_train, y_test):
    from sklearn.metrics import confusion_matrix, accuracy_score
    # Instantiate learning model (k = 3)
    classifier = KNeighborsClassifier(n_neighbors=3)

    # Fitting the model
    classifier.fit(X_train, y_train)

    # Predicting the Test set results
    y_pred = classifier.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    accuracy = accuracy_score(y_test, y_pred) * 100
    print('Accuracy of our model is equal ' + str(round(accuracy, 2)) + ' %.')


def mlp_classifier(X_train, X_test, y_train, y_test):
    from sklearn.neural_network import MLPClassifier
    from sklearn.metrics import confusion_matrix, accuracy_score
    mlp = MLPClassifier(hidden_layer_sizes=(13, 13, 13), max_iter=10)
    mlp.fit(X_train, y_train)

    predictions = mlp.predict(X_test)

    accuracy = accuracy_score(y_test, predictions) * 100
    print('Accuracy of our model is equal ' + str(round(accuracy, 2)) + ' %.')


if __name__ == "__main__":
    from sklearn.model_selection import train_test_split

    # import small dataset
    iris = datasets.load_iris()
    # X = iris.data[:, :2]  # we only take the first two features.
    X = iris.data
    y = iris.target

    # randomly choosing 20 points 
    indices = np.random.choice(len(X), 30)
    X = X[indices]
    y = y[indices]
    print(y)

    visualize3D(X, y)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    train(X_train, X_test, y_train, y_test)

    mlp_classifier(X_train, X_test, y_train, y_test)

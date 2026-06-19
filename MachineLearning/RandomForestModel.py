from .BaseMLModel import BaseMLModel
from sklearn.ensemble import RandomForestClassifier

class RandomForestModel(BaseMLModel):

    def __init__(
        self,
        n_estimators = 500, 
        max_depth = 34,
        class_weight = 'balanced_subsample',
        min_samples_split = 5,
        min_samples_leaf = 22,
        bootstrap = True,
        criterion = 'entropy',
        max_features = 'log2',
        random_state = 42,


        tuning_n_iter: int = 10,
        tuning_cv_splits: int = 3,
        tuning_n_jobs: int = 1
    ):
        
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.class_weight = class_weight
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.bootstrap = bootstrap
        self.criterion = criterion
        self.max_features = max_features

        self.tuning_n_iter = tuning_n_iter
        self.tuning_cv_splits = tuning_cv_splits
        self.tuning_n_jobs = tuning_n_jobs

        self.model = RandomForestClassifier(n_estimators=self.n_estimators, 
                                            max_depth=self.max_depth, 
                                            class_weight=self.class_weight, 
                                            min_samples_split=self.min_samples_split,
                                            min_samples_leaf=self.min_samples_leaf,
                                            random_state=self.random_state,
                                            bootstrap=self.bootstrap,
                                            criterion=self.criterion,
                                            max_features=self.max_features,
                                            verbose=0,
                                            n_jobs=-1) #only used when not tuning 
        
        self.target_recall = 0.80
        self.threshold = 0.095


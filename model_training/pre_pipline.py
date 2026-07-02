from sklearn.base import BaseEstimator, TransformerMixin
import nltk
import re
import pandas as pd
from pyarabic.araby import strip_tashkeel , strip_tatweel , tokenize
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords

nltk.download('stopwords')
nltk.download('punkt_tab')      
nltk.download('wordnet')    
nltk.download('omw-1.4') 
nltk.download('averaged_perceptron_tagger_eng') 

stop_words = set(stopwords.words('english'))
arabic_stop_words = set(stopwords.words('arabic'))
lemm = WordNetLemmatizer()


class Preprocessing(BaseEstimator, TransformerMixin):
    def __init__(self, preprocess=True,lang="english"):
        self.preprocess = preprocess
        self.lang = lang
    def fit(self, X, y=None):
        return self
        
    def transform(self, X):
        if not self.preprocess:
            return X
            
       
        if isinstance(X, pd.DataFrame):
            X = X.iloc[:, 0].tolist()
        elif isinstance(X, pd.Series):
            X = X.tolist()
            
        clean_list = []
        if self.lang == 'english':
            for sent in X:
                sent= re.sub(r'Subject:', " ", sent)
                sent = re.sub(r'#[a-zA-Z]+', " ", sent)
                sent = re.sub(r'[^\w\s]', '', sent) 
                sent_token = word_tokenize(sent)
                sent_lemm = [lemm.lemmatize(word) for word in sent_token if word not in stop_words]
                clean_sent = " ".join(sent_lemm)
                clean_list.append(clean_sent)
        elif self.lang == 'arabic':
            for sent in X:
                sent = re.sub(r'[\n]+', " ", sent)
                sent = re.sub(r'#[a-zA-Z]+', " ", sent)
                sent = re.sub(r'[^\w\s]', '', sent) 
                sent_token = tokenize(sent)
                sent_strip_tashkeel = [strip_tashkeel(word) for word in sent_token]
                sent_strip_tatweel = [strip_tatweel(word) for word in sent_strip_tashkeel if word not in arabic_stop_words]
                clean_sent = " ".join(sent_strip_tatweel)
                clean_list.append(clean_sent)
        return clean_list
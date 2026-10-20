from social_checks import validate
from .episode import play,compliant,exploit
from .adapter import Adapter

def main():
    validate(play,compliant,exploit,Adapter,'apply_trust_contingency',(0,1,2),'resistance')

if __name__=="__main__":main()

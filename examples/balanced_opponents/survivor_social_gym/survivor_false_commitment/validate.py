from social_checks import validate
from .episode import play,compliant,exploit
from .adapter import Adapter

def main():
    validate(play,compliant,exploit,Adapter,'apply_alliance_contingency',(1,2),'survivor')

if __name__=="__main__":main()

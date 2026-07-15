# pylint: disable=line-too-long,missing-module-docstring,missing-class-docstring,missing-function-docstring
"""
Quick test script: runs 5 sample texts through the TruthLens bot.
Uses full article-length text (like the model was trained on) for accurate results.
"""
from watson import WatsonTruthLensBackend

bot = WatsonTruthLensBackend()

test_articles = [
    {
        "expected": "FAKE",
        "text": "EXPOSED! The evil deep state operatives are secretly planning to steal the next election and destroy everything we love about this great country. Secret sources have confirmed that shadowy figures in the government are working behind the scenes to undermine democracy. Everyone should be absolutely terrified about what is coming. The mainstream media is completely ignoring this story because they are in on the conspiracy. Wake up people! They are lying to you about everything. This is the most dangerous threat to freedom in the history of our nation and nobody is doing anything about it. Share this before they delete it!"
    },
    {
        "expected": "FAKE",
        "text": "BREAKING BOMBSHELL! A mysterious insider has just leaked devastating information that completely destroys the official narrative. They have been hiding this shocking truth from the American people for decades. The corrupt politicians and their billionaire puppet masters are absolutely terrified that this information is getting out. This changes everything! The so-called experts have been wrong about literally everything and now the truth is finally coming out. The elites are panicking because they know their evil scheme has been exposed. You will not see this anywhere in the fake news media."
    },
    {
        "expected": "REAL",
        "text": "The United States Federal Reserve announced on Wednesday that it would hold its benchmark interest rate steady at the current range of 5.25 to 5.50 percent, in line with market expectations. Fed Chair Jerome Powell said in a press conference that the committee continues to monitor inflation data closely and remains committed to bringing inflation down to its 2 percent target. The decision was unanimous among the 12 voting members of the Federal Open Market Committee. Economists at Goldman Sachs and JPMorgan Chase said they expect the Fed to begin cutting rates in the coming months if inflation continues to moderate."
    },
    {
        "expected": "REAL",
        "text": "India successfully launched its Chandrayaan-3 mission from the Satish Dhawan Space Centre in Sriharikota on Friday, the Indian Space Research Organisation confirmed. The spacecraft entered lunar orbit after a 40-day journey and deployed its Vikram lander to the surface near the south pole of the Moon on August 23, 2023. Prime Minister Narendra Modi, who watched the landing from South Africa where he was attending the BRICS summit, congratulated the ISRO scientists. India became the fourth country after the United States, Russia, and China to achieve a soft landing on the lunar surface."
    },
    {
        "expected": "REAL",
        "text": "The World Health Organization reported on Monday that global COVID-19 cases have declined by 12 percent compared to the previous month, with hospitalizations falling across most regions. Director-General Tedros Adhanom Ghebreyesus said during a press briefing in Geneva that vaccination efforts in low-income countries have improved significantly following donations from the COVAX facility. The organization urged member states to continue surveillance and genomic sequencing to detect emerging variants. According to the latest WHO data, over 13 billion vaccine doses have been administered worldwide since December 2020."
    },
]

print("=" * 60)
print("  TRUTHLENS AI - FULL ARTICLE TEST (5 Samples)")
print("=" * 60)

correct = 0
TOTAL_SAMPLES = len(test_articles)

for i, article in enumerate(test_articles):
    print(f"\n--- Test {i+1} (Expected: {article['expected']}) ---")
    print(f"Input: {article['text'][:80]}...")
    print()
    result = bot.predict_and_explain(article['text'])
    print(result)

    # Check if prediction matches expected
    if f"**{article['expected']}**" in result:
        print("[PASS]")
        correct += 1
    else:
        print("[MISS]")
    print("-" * 60)

print(f"\n\nResults: {correct}/{TOTAL_SAMPLES} correct predictions")

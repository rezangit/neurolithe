#!/usr/bin/env python3
"""Writes the long conversation `lena-theo` into eval/retrieval.json.

Why it exists: multi-fact questions ("what activities has X done with her
family?") need several facts from turns spread across many sessions, inside
a conversation long enough that one broad node (here "Lena's family" and
"Lena's kids") holds 60+ facts, most of them NOT answers. The short
conversations cannot show that problem, so the 0.9 work is measured here.

All people, places and events are invented. Each turn's facts are what a
good extractor would take from it (fixture mode), with the entities it
would name. Run: python3 eval/long_conversation.py  (idempotent: replaces
the conversation if present).
"""
import json
import pathlib

FAM = ["Lena's family", "group", "with"]
KIDS = ["Lena's kids", "group", "with"]
LENA = ["Lena", "person", "did"]
THEO = ["Theo", "person", "did"]
MARCO = ["Lena's husband Marco", "person", "did"]
NOAH = ["Lena's son Noah", "person", "about"]
IVY = ["Lena's daughter Ivy", "person", "about"]


def f(text, *ents, when=None):
    out = {"fact": text, "ents": [list(e) for e in ents]}
    if when:
        out["when"] = when
    return out


# (date, text, [facts]); sessions are the distinct dates.
TURNS = [
    # --- session 1
    ("2026-01-10", "Theo: Happy new year! How were the holidays at your place?", []),
    ("2026-01-10", "Lena: Busy but lovely. Last Sunday we took the kids ice skating at the outdoor rink downtown; Ivy fell twice and laughed every time.",
     [f("Lena took her kids ice skating at the outdoor rink downtown last Sunday.", LENA, KIDS, ["ice skating", "activity", "did"], ["outdoor rink downtown", "place", "visited"], when="last Sunday"),
      f("Lena's daughter Ivy fell twice while ice skating and laughed each time.", IVY, ["ice skating", "activity", "did"])]),
    ("2026-01-10", "Lena: Noah has a peanut allergy, so holiday parties are always a bit stressful for our family.",
     [f("Lena's son Noah has a peanut allergy.", NOAH, ["peanut allergy", "thing", "about"]),
      f("Holiday parties are stressful for Lena's family because of Noah's allergy.", FAM, NOAH)]),
    ("2026-01-10", "Theo: That sounds hard. I spent the break reading 'The Salt Road', a novel about desert traders. Couldn't put it down.",
     [f("Theo read the novel 'The Salt Road' over the holiday break and couldn't put it down.", THEO, ["The Salt Road", "title", "about"], ["reading", "activity", "did"])]),
    ("2026-01-10", "Lena: I'll add it to my list. Marco's mother is staying with us until the end of January.",
     [f("Marco's mother is staying with Lena's family until the end of January.", FAM, ["Marco's mother", "person", "about"])]),
    # --- session 2
    ("2026-01-24", "Lena: Our family has decided to save for a bigger car this year; the old one barely fits the four of us.",
     [f("Lena's family is saving for a bigger car this year.", FAM, ["car", "thing", "plans"]),
      f("Lena's family has four people.", FAM)]),
    ("2026-01-24", "Theo: Sensible. I signed up for guitar lessons on Thursday evenings.",
     [f("Theo signed up for guitar lessons on Thursday evenings.", THEO, ["guitar lessons", "activity", "did"], ["guitar", "thing", "about"])]),
    ("2026-01-24", "Lena: Ivy started a Saturday pottery class at the community centre. Her first piece was a lopsided little bowl.",
     [f("Lena's daughter Ivy started a Saturday pottery class at the community centre.", IVY, ["pottery class", "activity", "attended"], ["community centre", "place", "visited"]),
      f("Ivy made a lopsided little bowl in her first pottery class.", IVY, ["pottery class", "activity", "made"], ["bowl", "thing", "made"])]),
    ("2026-01-24", "Lena: Marco has been working night shifts at the hospital all month, so the family barely sees him.",
     [f("Lena's husband Marco works night shifts at the hospital this month.", MARCO, ["hospital", "organization", "works_at"]),
      f("Lena's family rarely sees Marco because of his night shifts.", FAM, MARCO)]),
    # --- session 3
    ("2026-02-07", "Theo: How's the family doing?", []),
    ("2026-02-07", "Lena: Good. Last weekend we all went to the aquarium; the kids stood at the shark tunnel for twenty minutes.",
     [f("Lena's family went to the aquarium last weekend.", FAM, ["aquarium", "place", "visited"], when="last weekend"),
      f("Lena's kids watched the shark tunnel at the aquarium for twenty minutes.", KIDS, ["aquarium", "place", "visited"])]),
    ("2026-02-07", "Lena: Ivy lost her first tooth that same night and insisted the tooth fairy would come to the aquarium too.",
     [f("Lena's daughter Ivy lost her first tooth.", IVY, ["tooth", "thing", "about"])]),
    ("2026-02-07", "Theo: Ha! I learned my first full song on guitar this week, 'Wild Mountain Thyme'.",
     [f("Theo learned his first full song on guitar, 'Wild Mountain Thyme'.", THEO, ["guitar", "thing", "did"], ["Wild Mountain Thyme", "title", "about"])]),
    ("2026-02-07", "Lena: Our family argues every week about chores. Noah refuses to empty the dishwasher.",
     [f("Lena's family argues every week about chores.", FAM, ["chores", "thing", "about"]),
      f("Lena's son Noah refuses to empty the dishwasher.", NOAH, ["chores", "thing", "dislikes"])]),
    # --- session 4
    ("2026-02-21", "Lena: I ran my first race last Saturday, the 5K Valentine Run by the river. 31 minutes!",
     [f("Lena ran her first race, the 5K Valentine Run by the river, last Saturday in 31 minutes.", LENA, ["Valentine Run", "event", "attended"], ["running", "activity", "did"], when="last Saturday")]),
    ("2026-02-21", "Theo: Congratulations! Was the family there?",
     []),
    ("2026-02-21", "Lena: Yes, Marco and the kids waited at the finish with a sign. Noah made it himself.",
     [f("Lena's husband Marco and the kids waited at the finish of Lena's race with a sign.", MARCO, KIDS, ["Valentine Run", "event", "attended"]),
      f("Lena's son Noah made a sign for Lena's race.", NOAH, ["sign", "thing", "made"])]),
    ("2026-02-21", "Theo: Lovely. I finished 'Paper Lanterns', the essay collection you recommended.",
     [f("Theo finished the essay collection 'Paper Lanterns' that Lena recommended.", THEO, ["Paper Lanterns", "title", "about"], ["reading", "activity", "did"])]),
    ("2026-02-21", "Lena: Our family doctor says Noah should see an allergist again in the spring.",
     [f("Lena's family doctor says Noah should see an allergist again in the spring.", FAM, NOAH, ["family doctor", "person", "about"])]),
    # --- session 5
    ("2026-03-07", "Theo: Any plans for spring break?", []),
    ("2026-03-07", "Lena: We're thinking about a cabin trip, but the family budget is tight because of the car savings.",
     [f("Lena's family is considering a cabin trip for spring break.", FAM, ["cabin trip", "event", "plans"]),
      f("Lena's family budget is tight because they are saving for a car.", FAM, ["car", "thing", "plans"])]),
    ("2026-03-07", "Lena: Ivy brought home a clay owl from pottery class; it sits on the kitchen windowsill now.",
     [f("Lena's daughter Ivy made a clay owl in her pottery class.", IVY, ["pottery class", "activity", "made"], ["clay owl", "thing", "made"]),
      f("Ivy's clay owl sits on the kitchen windowsill.", ["clay owl", "thing", "about"])]),
    ("2026-03-07", "Theo: I'm planning a road trip along the coast in May, two weeks, just me and the old van.",
     [f("Theo is planning a two-week road trip along the coast in May in his old van.", THEO, ["coast road trip", "event", "plans"], ["Theo's van", "thing", "owns"])]),
    ("2026-03-07", "Lena: Marco cooked his grandmother's lasagna for the whole family on Sunday. The kids had thirds.",
     [f("Lena's husband Marco cooked his grandmother's lasagna for the family on Sunday.", MARCO, FAM, ["lasagna", "thing", "made"], when="Sunday"),
      f("Lena's kids had thirds of Marco's lasagna.", KIDS, ["lasagna", "thing", "likes"])]),
    # --- session 6
    ("2026-03-21", "Lena: Spring break turned out great. Last week we went to the cabin at Fern Lake and took the kids kayaking for the first time.",
     [f("Lena's family stayed at a cabin at Fern Lake over spring break last week.", FAM, ["Fern Lake", "place", "visited"], ["cabin trip", "event", "attended"], when="last week"),
      f("Lena took her kids kayaking for the first time at Fern Lake.", LENA, KIDS, ["kayaking", "activity", "did"], ["Fern Lake", "place", "visited"])]),
    ("2026-03-21", "Lena: Noah tipped his kayak over and swam to shore laughing. Ivy refused to get wet.",
     [f("Lena's son Noah tipped his kayak over at Fern Lake and swam to shore.", NOAH, ["kayaking", "activity", "did"]),
      f("Lena's daughter Ivy refused to get wet while kayaking.", IVY, ["kayaking", "activity", "dislikes"])]),
    ("2026-03-21", "Theo: Brilliant. I picked up 'The Glass Orchard' at the library, a mystery set in an apple farm.",
     [f("Theo borrowed 'The Glass Orchard', a mystery set on an apple farm, from the library.", THEO, ["The Glass Orchard", "title", "about"], ["library", "place", "visited"])]),
    ("2026-03-21", "Lena: The family car broke down on the way home, which didn't help the savings plan.",
     [f("Lena's family car broke down on the way home from Fern Lake.", FAM, ["car", "thing", "owns"])]),
    # --- session 7
    ("2026-04-04", "Theo: Did the car get fixed?", []),
    ("2026-04-04", "Lena: Yes, 600 dollars. Marco now wants the family to bike more instead of driving.",
     [f("Fixing Lena's family car cost 600 dollars.", FAM, ["car", "thing", "owns"]),
      f("Lena's husband Marco wants the family to bike more instead of driving.", MARCO, FAM, ["biking", "activity", "plans"])]),
    ("2026-04-04", "Lena: I ran the Spring Hill 10K last Sunday. Hilly, but I finished in 66 minutes.",
     [f("Lena ran the Spring Hill 10K last Sunday and finished in 66 minutes.", LENA, ["Spring Hill 10K", "event", "attended"], ["running", "activity", "did"], when="last Sunday")]),
    ("2026-04-04", "Theo: Impressive. My guitar teacher has me working on 'Blackbird' now. My fingers hurt.",
     [f("Theo is learning 'Blackbird' on guitar with his teacher.", THEO, ["Blackbird", "title", "about"], ["guitar", "thing", "did"])]),
    ("2026-04-04", "Lena: Ivy's teacher says she is reading two grades above her level.",
     [f("Lena's daughter Ivy reads two grades above her level, says her teacher.", IVY, ["reading", "activity", "about"])]),
    # --- session 8
    ("2026-04-18", "Lena: Saturday we all biked the river trail to the old mill and had a picnic there. Marco's idea worked.",
     [f("Lena's family biked the river trail to the old mill on Saturday and had a picnic there.", FAM, ["river trail", "place", "visited"], ["old mill", "place", "visited"], ["biking", "activity", "did"], when="Saturday"),
      f("Biking was Marco's idea and it worked for Lena's family.", MARCO, FAM, ["biking", "activity", "likes"])]),
    ("2026-04-18", "Theo: Lovely. Did Noah keep up?", []),
    ("2026-04-18", "Lena: He raced ahead the whole way. Ivy rode in the trailer and fell asleep.",
     [f("Lena's son Noah raced ahead on the bike ride.", NOAH, ["biking", "activity", "did"]),
      f("Lena's daughter Ivy rode in the bike trailer and fell asleep.", IVY, ["bike trailer", "thing", "about"])]),
    ("2026-04-18", "Lena: Marco's mother called; she wants the family to visit her in Porto this summer.",
     [f("Marco's mother wants Lena's family to visit her in Porto this summer.", FAM, ["Marco's mother", "person", "about"], ["Porto", "place", "plans"])]),
    ("2026-04-18", "Theo: Porto is wonderful. I just finished 'The Glass Orchard'; the ending was a surprise.",
     [f("Theo finished reading 'The Glass Orchard' and found the ending surprising.", THEO, ["The Glass Orchard", "title", "about"], ["reading", "activity", "did"])]),
    # --- session 9
    ("2026-05-02", "Theo: Leaving on the road trip tomorrow! First stop is the lighthouse at Gull Point.", [
        f("Theo leaves on his coast road trip tomorrow; the first stop is the lighthouse at Gull Point.", THEO, ["coast road trip", "event", "attended"], ["Gull Point lighthouse", "place", "plans"])]),
    ("2026-05-02", "Lena: Safe travels! Our family is doing a bake sale at school next week to raise money for the library.",
     [f("Lena's family is doing a bake sale at school next week to raise money for the library.", FAM, ["bake sale", "event", "plans"], ["school", "organization", "about"])]),
    ("2026-05-02", "Lena: Marco will make his olive bread for it; it's the one thing he bakes.",
     [f("Lena's husband Marco will bake his olive bread for the school bake sale.", MARCO, ["olive bread", "thing", "made"], ["bake sale", "event", "plans"])]),
    ("2026-05-02", "Lena: Noah's allergist appointment is finally booked for June.",
     [f("Lena's son Noah has an allergist appointment booked for June.", NOAH, ["allergist", "person", "about"])]),
    # --- session 10
    ("2026-05-09", "Theo: Made it to Gull Point. Climbed the lighthouse at sunset, 212 steps.",
     [f("Theo climbed the 212 steps of the Gull Point lighthouse at sunset on his road trip.", THEO, ["Gull Point lighthouse", "place", "visited"], ["coast road trip", "event", "attended"])]),
    ("2026-05-09", "Lena: Beautiful! The bake sale raised 340 dollars; Marco's olive bread sold out first.",
     [f("The school bake sale raised 340 dollars.", ["bake sale", "event", "about"]),
      f("Lena's husband Marco's olive bread sold out first at the bake sale.", MARCO, ["olive bread", "thing", "made"])]),
    ("2026-05-09", "Lena: Ivy made a little vase in pottery for her grandmother's birthday.",
     [f("Lena's daughter Ivy made a little vase in pottery class for her grandmother's birthday.", IVY, ["pottery class", "activity", "made"], ["vase", "thing", "made"])]),
    ("2026-05-09", "Theo: Next I'm heading to the tide pools at Seal Cove.",
     [f("Theo is heading next to the tide pools at Seal Cove on his road trip.", THEO, ["Seal Cove", "place", "plans"], ["coast road trip", "event", "attended"])]),
    # --- session 11
    ("2026-05-14", "Theo: Seal Cove was amazing, saw an octopus in a tide pool. Then two nights camping at Redwood Flats.",
     [f("Theo saw an octopus in a tide pool at Seal Cove on his road trip.", THEO, ["Seal Cove", "place", "visited"], ["coast road trip", "event", "attended"]),
      f("Theo camped two nights at Redwood Flats on his road trip.", THEO, ["Redwood Flats", "place", "visited"], ["coast road trip", "event", "attended"])]),
    ("2026-05-14", "Lena: Jealous! Here the family is stuck in exam season; Noah has spelling tests every day.",
     [f("Lena's family is in exam season.", FAM),
      f("Lena's son Noah has spelling tests every day.", NOAH, ["spelling tests", "thing", "about"])]),
    ("2026-05-14", "Lena: Marco grilled salmon for the family last night to celebrate Noah's test scores.",
     [f("Lena's husband Marco grilled salmon for the family to celebrate Noah's test scores.", MARCO, FAM, ["salmon", "thing", "made"], when="last night")]),
    ("2026-05-14", "Theo: Well deserved. I'm reading 'North of Quiet' by the campfire, a memoir about a lighthouse keeper.",
     [f("Theo is reading 'North of Quiet', a memoir about a lighthouse keeper.", THEO, ["North of Quiet", "title", "about"], ["reading", "activity", "did"])]),
    # --- session 12
    ("2026-05-20", "Theo: Last big stop: the harbour town of Port Ellis, great fish market. Heading home Sunday.",
     [f("Theo visited the harbour town of Port Ellis and its fish market on his road trip.", THEO, ["Port Ellis", "place", "visited"], ["coast road trip", "event", "attended"]),
      f("Theo heads home from his road trip on Sunday.", THEO, ["coast road trip", "event", "attended"])]),
    ("2026-05-20", "Lena: Our family went bowling on Friday for Noah's birthday; Ivy beat everyone with the bumpers up.",
     [f("Lena's family went bowling on Friday for Noah's birthday.", FAM, NOAH, ["bowling", "activity", "did"], when="Friday"),
      f("Lena's daughter Ivy won at bowling with the bumpers up.", IVY, ["bowling", "activity", "did"])]),
    ("2026-05-20", "Lena: Noah turned nine. He wants a microscope more than anything.",
     [f("Lena's son Noah turned nine.", NOAH),
      f("Lena's son Noah wants a microscope.", NOAH, ["microscope", "thing", "likes"])]),
    ("2026-05-20", "Theo: Give him my best. My van needs new tyres after all those miles.",
     [f("Theo's van needs new tyres after the road trip.", THEO, ["Theo's van", "thing", "owns"])]),
    # --- session 13
    ("2026-06-03", "Lena: Welcome back! How was the end of the trip?", []),
    ("2026-06-03", "Theo: Good. Coming home I stopped one night in the vineyard valley at Alder Creek.",
     [f("On the way home from his road trip, Theo stopped one night in the vineyard valley at Alder Creek.", THEO, ["Alder Creek", "place", "visited"], ["coast road trip", "event", "attended"])]),
    ("2026-06-03", "Lena: Noah's allergist visit went well; the allergy is milder than before.",
     [f("Lena's son Noah's peanut allergy is milder than before, the allergist says.", NOAH, ["peanut allergy", "thing", "about"], ["allergist", "person", "about"])]),
    ("2026-06-03", "Lena: The family has started a Sunday board game night. Marco always wins at Ticket to Ride.",
     [f("Lena's family started a Sunday board game night.", FAM, ["board game night", "activity", "did"]),
      f("Lena's husband Marco always wins at Ticket to Ride.", MARCO, ["Ticket to Ride", "title", "likes"])]),
    ("2026-06-03", "Theo: I learned 'Here Comes the Sun' on guitar during the trip, played it at the campsite.",
     [f("Theo learned 'Here Comes the Sun' on guitar and played it at a campsite during his road trip.", THEO, ["Here Comes the Sun", "title", "about"], ["guitar", "thing", "did"])]),
    # --- session 14
    ("2026-06-17", "Lena: School's out. Last weekend we took the kids to the science museum; Noah spent an hour at the microscope station.",
     [f("Lena took her kids to the science museum last weekend.", LENA, KIDS, ["science museum", "place", "visited"], when="last weekend"),
      f("Lena's son Noah spent an hour at the microscope station at the science museum.", NOAH, ["science museum", "place", "visited"], ["microscope", "thing", "likes"])]),
    ("2026-06-17", "Theo: Did you get him a microscope for his birthday in the end?",
     []),
    ("2026-06-17", "Lena: Marco did. Now the family kitchen is full of slides of onion skin.",
     [f("Lena's husband Marco gave Noah a microscope for his birthday.", MARCO, NOAH, ["microscope", "thing", "owns"]),
      f("Lena's family kitchen is full of microscope slides of onion skin.", FAM, ["microscope", "thing", "about"])]),
    ("2026-06-17", "Lena: Ivy's pottery class had a show; she displayed a blue fish plate.",
     [f("Lena's daughter Ivy displayed a blue fish plate at her pottery class show.", IVY, ["pottery class", "activity", "made"], ["fish plate", "thing", "made"])]),
    ("2026-06-17", "Theo: I need a new book for summer. Just started 'Iron and Honey', a beekeeping novel.",
     [f("Theo started reading 'Iron and Honey', a beekeeping novel.", THEO, ["Iron and Honey", "title", "about"], ["reading", "activity", "did"])]),
    # --- session 15
    ("2026-07-01", "Theo: Is the Porto trip on?", []),
    ("2026-07-01", "Lena: Yes, we fly on the 20th. The family is nervous about Noah's allergy on the plane.",
     [f("Lena's family flies to Porto on July 20th.", FAM, ["Porto", "place", "plans"]),
      f("Lena's family is nervous about Noah's allergy on the plane.", FAM, NOAH, ["peanut allergy", "thing", "about"])]),
    ("2026-07-01", "Lena: Marco made paella for the family on Sunday as practice for cooking at his mother's.",
     [f("Lena's husband Marco made paella for the family on Sunday.", MARCO, FAM, ["paella", "thing", "made"], when="Sunday")]),
    ("2026-07-01", "Lena: I signed up for a half marathon in October. Training starts now.",
     [f("Lena signed up for a half marathon in October.", LENA, ["half marathon", "event", "plans"], ["running", "activity", "plans"])]),
    ("2026-07-01", "Theo: Good luck! Ivy still doing pottery?",
     []),
    ("2026-07-01", "Lena: Summer break for the class, but she's asking for a pottery wheel.",
     [f("Lena's daughter Ivy wants a pottery wheel.", IVY, ["pottery wheel", "thing", "likes"])]),
    # --- session 16
    ("2026-07-15", "Lena: Last Saturday I did the Lakeside 8K as a training run, 47 minutes.",
     [f("Lena ran the Lakeside 8K last Saturday as a training run in 47 minutes.", LENA, ["Lakeside 8K", "event", "attended"], ["running", "activity", "did"], when="last Saturday")]),
    ("2026-07-15", "Theo: You're getting fast. My guitar teacher says I'm ready to try fingerpicking.",
     [f("Theo's guitar teacher says Theo is ready to try fingerpicking.", THEO, ["guitar", "thing", "did"])]),
    ("2026-07-15", "Lena: Our family packed the whole house into four suitcases. Ivy wants to bring her clay owl.",
     [f("Lena's family packed for Porto into four suitcases.", FAM, ["Porto", "place", "plans"]),
      f("Lena's daughter Ivy wants to bring her clay owl to Porto.", IVY, ["clay owl", "thing", "owns"])]),
    ("2026-07-15", "Lena: Noah is reading about Portuguese ships to prepare.",
     [f("Lena's son Noah is reading about Portuguese ships before the trip.", NOAH, ["reading", "activity", "did"])]),
    # --- session 17
    ("2026-08-05", "Theo: How was Porto?", []),
    ("2026-08-05", "Lena: Wonderful. We took the family on a boat tour of the river and the kids loved the bridges.",
     [f("Lena's family took a boat tour of the river in Porto.", FAM, ["Porto", "place", "visited"], ["boat tour", "activity", "did"]),
      f("Lena's kids loved the bridges on the Porto boat tour.", KIDS, ["Porto", "place", "visited"])]),
    ("2026-08-05", "Lena: Marco's mother taught Ivy to make custard tarts. Noah's allergy was fine the whole time.",
     [f("Marco's mother taught Lena's daughter Ivy to make custard tarts in Porto.", IVY, ["Marco's mother", "person", "with"], ["custard tarts", "thing", "made"]),
      f("Lena's son Noah's allergy was fine during the Porto trip.", NOAH, ["peanut allergy", "thing", "about"])]),
    ("2026-08-05", "Theo: Sounds perfect. I finished 'Iron and Honey' on the beach last week.",
     [f("Theo finished reading 'Iron and Honey' on the beach last week.", THEO, ["Iron and Honey", "title", "about"], ["reading", "activity", "did"], when="last week")]),
    ("2026-08-05", "Lena: The family is jet-lagged, everyone is up at 5am.",
     [f("Lena's family is jet-lagged and up at 5am.", FAM)]),
    # --- session 18
    ("2026-08-19", "Theo: Recovered from the jet lag?", []),
    ("2026-08-19", "Lena: Mostly. Marco cooked a Portuguese stew for the family to remember the trip.",
     [f("Lena's husband Marco cooked a Portuguese stew for the family to remember the trip.", MARCO, FAM, ["Portuguese stew", "thing", "made"])]),
    ("2026-08-19", "Lena: Last Sunday we went to the county fair with the kids; Noah won a goldfish at the ring toss.",
     [f("Lena went to the county fair with her kids last Sunday.", LENA, KIDS, ["county fair", "event", "attended"], when="last Sunday"),
      f("Lena's son Noah won a goldfish at the ring toss at the county fair.", NOAH, ["goldfish", "thing", "owns"], ["county fair", "event", "attended"])]),
    ("2026-08-19", "Lena: The goldfish is called Captain. The family now has a pet, Ivy is thrilled.",
     [f("Lena's family's goldfish is called Captain.", FAM, ["Captain", "pet", "owns"]),
      f("Lena's daughter Ivy is thrilled the family has a pet.", IVY, ["Captain", "pet", "likes"])]),
    ("2026-08-19", "Theo: Ha, welcome Captain. I'm learning 'Vincent' on guitar now, my hardest song yet.",
     [f("Theo is learning 'Vincent' on guitar, his hardest song yet.", THEO, ["Vincent", "title", "about"], ["guitar", "thing", "did"])]),
    ("2026-08-19", "Lena: Our family budget took a hit from Porto, so the car will wait until next year.",
     [f("Lena's family delayed buying a car until next year because of the Porto trip.", FAM, ["car", "thing", "plans"])]),
    # --- sessions 19-24: everyday family talk that answers none of the
    # aggregate questions (plans not done, routines, health, school), so the
    # family node grows past 60 facts mostly made of non-answers.
    ("2026-09-02", "Theo: Back to school already?", []),
    ("2026-09-02", "Lena: Yes. The family's mornings are chaos again; we leave the house at 7:40.",
     [f("Lena's family leaves the house at 7:40 on school mornings.", FAM),
      f("Lena's family's school mornings are chaotic.", FAM)]),
    ("2026-09-02", "Lena: Noah is in fourth grade now and Ivy started second grade.",
     [f("Lena's son Noah is in fourth grade.", NOAH, ["school", "organization", "about"]),
      f("Lena's daughter Ivy started second grade.", IVY, ["school", "organization", "about"]),
      f("Both of Lena's kids are back at school.", KIDS, ["school", "organization", "about"])]),
    ("2026-09-02", "Lena: We'd love to take the family skiing this winter, but it's expensive.",
     [f("Lena's family would like to go skiing this winter but finds it expensive.", FAM, ["skiing", "activity", "plans"])]),
    ("2026-09-02", "Theo: Skiing is pricey. I've got a pile of books I haven't touched yet.",
     [f("Theo has a pile of books he hasn't read yet.", THEO, ["reading", "activity", "plans"])]),
    ("2026-09-16", "Lena: The family has a new rule: no screens at dinner.",
     [f("Lena's family has a rule of no screens at dinner.", FAM, ["screens", "thing", "dislikes"])]),
    ("2026-09-16", "Lena: The kids complained for a week, now they actually talk at the table.",
     [f("Lena's kids complained about the no-screens rule for a week.", KIDS, ["screens", "thing", "dislikes"]),
      f("Lena's kids now talk at the dinner table.", KIDS)]),
    ("2026-09-16", "Lena: Marco's schedule changed to days, so the family eats together every evening.",
     [f("Lena's husband Marco now works day shifts.", MARCO, ["hospital", "organization", "works_at"]),
      f("Lena's family eats dinner together every evening now.", FAM)]),
    ("2026-09-16", "Theo: That's a big change. Does Ivy still want a pottery wheel?",
     []),
    ("2026-09-16", "Lena: Every day. The family agreed she can have one for her birthday if she keeps her room tidy.",
     [f("Lena's family agreed Ivy can have a pottery wheel for her birthday if she keeps her room tidy.", FAM, IVY, ["pottery wheel", "thing", "plans"])]),
    ("2026-09-30", "Lena: Flu season hit early; the whole family was sick last week.",
     [f("Lena's whole family was sick with the flu last week.", FAM, ["flu", "thing", "about"], when="last week")]),
    ("2026-09-30", "Lena: Noah missed three days of school and Ivy missed two.",
     [f("Lena's son Noah missed three days of school with the flu.", NOAH, ["school", "organization", "about"]),
      f("Lena's daughter Ivy missed two days of school with the flu.", IVY, ["school", "organization", "about"])]),
    ("2026-09-30", "Lena: My half marathon training is on pause until I feel better.",
     [f("Lena paused her half marathon training while sick.", LENA, ["half marathon", "event", "plans"], ["running", "activity", "plans"])]),
    ("2026-09-30", "Theo: Get well. I bought a capo for the guitar, small luxury.",
     [f("Theo bought a capo for his guitar.", THEO, ["guitar", "thing", "owns"])]),
    ("2026-10-14", "Lena: The family is planning Halloween costumes. Noah wants to be a microscope, of course.",
     [f("Lena's family is planning Halloween costumes.", FAM, ["Halloween", "event", "plans"]),
      f("Lena's son Noah wants to dress up as a microscope for Halloween.", NOAH, ["Halloween", "event", "plans"], ["microscope", "thing", "likes"])]),
    ("2026-10-14", "Lena: Ivy wants to be a goldfish like Captain.",
     [f("Lena's daughter Ivy wants to dress up as a goldfish for Halloween.", IVY, ["Captain", "pet", "likes"], ["Halloween", "event", "plans"])]),
    ("2026-10-14", "Lena: Marco's mother is coming to stay with the family for Christmas.",
     [f("Marco's mother is coming to stay with Lena's family for Christmas.", FAM, ["Marco's mother", "person", "plans"])]),
    ("2026-10-14", "Lena: Our family has been arguing about whether to get a dog too.",
     [f("Lena's family is arguing about whether to get a dog.", FAM, ["dog", "pet", "plans"])]),
    ("2026-10-14", "Theo: A dog and a goldfish? Brave.",
     []),
    ("2026-10-28", "Lena: We decided against the dog for now; the family has enough going on.",
     [f("Lena's family decided against getting a dog for now.", FAM, ["dog", "pet", "dislikes"])]),
    ("2026-10-28", "Lena: The kids' school asked parents to volunteer for the winter concert.",
     [f("Lena's kids' school asked parents to volunteer for the winter concert.", KIDS, ["winter concert", "event", "plans"], ["school", "organization", "about"])]),
    ("2026-10-28", "Lena: Marco volunteered to run the sound for the concert.",
     [f("Lena's husband Marco volunteered to run the sound for the school winter concert.", MARCO, ["winter concert", "event", "plans"])]),
    ("2026-10-28", "Lena: The family calendar on the fridge is completely full until December.",
     [f("Lena's family calendar on the fridge is full until December.", FAM, ["family calendar", "thing", "owns"])]),
    ("2026-10-28", "Lena: Noah wants to join a chess club; Ivy wants to join anything Noah joins.",
     [f("Lena's son Noah wants to join a chess club.", NOAH, ["chess club", "organization", "plans"]),
      f("Lena's daughter Ivy wants to join whatever Noah joins.", IVY, NOAH)]),
    ("2026-11-11", "Lena: Our family's heating broke during the first cold night.",
     [f("Lena's family's heating broke during the first cold night.", FAM, ["heating", "thing", "owns"])]),
    ("2026-11-11", "Lena: The repair cost 900 dollars, so the family budget is tight again.",
     [f("The heating repair cost Lena's family 900 dollars.", FAM, ["heating", "thing", "owns"]),
      f("Lena's family budget is tight again after the heating repair.", FAM)]),
    ("2026-11-11", "Lena: The kids slept in our bed for two nights to keep warm.",
     [f("Lena's kids slept in their parents' bed for two nights to keep warm.", KIDS)]),
    ("2026-11-11", "Theo: Ouch. Stay warm. I'm halfway through a new book but I keep forgetting the title.",
     [f("Theo is halfway through a book whose title he keeps forgetting.", THEO, ["reading", "activity", "did"])]),
    ("2026-11-11", "Lena: Marco says the family should finally make a proper emergency fund.",
     [f("Lena's husband Marco wants the family to build an emergency fund.", MARCO, FAM, ["emergency fund", "thing", "plans"])]),
]

QUESTIONS = [
    # Multi-turn aggregates: evidence across 3-6 sessions, among 60+ facts
    # on Lena's family / kids that do not answer them.
    ("What sports has Lena's family done together?",
     ["t2", "t25", "t34", "t52"], "aggregate"),
    ("Which places has Lena's family visited this year?",
     ["t11", "t25", "t34", "t60", "t76", "t82"], "aggregate"),
    ("Which books has Theo read?",
     ["t4", "t18", "t38", "t50", "t78"], "aggregate"),
    ("What races has Lena run?",
     ["t15", "t31", "t71"], "aggregate"),
    ("Where did Theo stop on his road trip?",
     ["t43", "t47", "t51", "t56"], "aggregate"),
    ("What has Ivy made in her pottery class?",
     ["t8", "t22", "t45", "t63"], "aggregate"),
    ("What dishes has Marco cooked for the family?",
     ["t24", "t49", "t67", "t81"], "aggregate"),
    ("Which songs has Theo learned on the guitar?",
     ["t13", "t32", "t59", "t84"], "aggregate"),
    # Single-turn questions, to check nothing is lost on them.
    ("What is Noah allergic to?", ["t3"], "single"),
    ("How long did the Spring Hill 10K take Lena?", ["t31"], "single"),
    ("How much did the bake sale raise?", ["t44"], "single"),
    ("What is the family goldfish called?", ["t83"], "single"),
    ("Who always wins at Ticket to Ride?", ["t58"], "single"),
    ("How many steps does the Gull Point lighthouse have?", ["t43"], "single"),
    ("Where does Marco work?", ["t9"], "single"),
    ("What did Ivy lose in February?", ["t12"], "single"),
    ("What did Noah win at the county fair?", ["t82"], "single"),
    ("When does Lena's family fly to Porto?", ["t66"], "single"),
]


def main():
    path = pathlib.Path(__file__).with_name("retrieval.json")
    data = json.loads(path.read_text())
    turns = []
    for i, (date, text, facts) in enumerate(TURNS, start=1):
        t = {"id": f"t{i}", "date": date, "text": text}
        if facts:
            t["facts"] = facts
        turns.append(t)
    ids = {t["id"] for t in turns}
    qs = []
    for q, ev, group in QUESTIONS:
        assert all(e in ids for e in ev), (q, ev)
        qs.append({"q": q, "evidence": ev, "group": group})
    conv = {"id": "lena-theo", "turns": turns, "questions": qs}
    data["conversations"] = [c for c in data["conversations"] if c["id"] != "lena-theo"]
    data["conversations"].append(conv)
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    n_facts = sum(len(t.get("facts", [])) for t in turns)
    print(f"{len(turns)} turns, {n_facts} facts, {len(qs)} questions")


if __name__ == "__main__":
    main()

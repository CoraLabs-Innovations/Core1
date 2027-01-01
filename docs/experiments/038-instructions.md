# 038: all instructions in full

These are the exact words that the model gets in the test of [038](038.md). They were taken from the code with the checksum that the page names. A program puts the right text in place of the words in curly brackets. `{COMMON}` stands for the first text. All who answer get it, and so do the steps that sort the notes and write the cards.

## The general advice, `{COMMON}`

It says how choices show in chats. We wrote it with the practice people in mind, see [the limits](038.md#problems-we-know-about-before-the-start).

````text
A standing choice can be spread over two chats: first the options, later the pick. Chats can point to each other by a reference; references that end in the same words belong to one matter, but each reference has its own list. "The second one" means the second way in the list with exactly the same reference. If a matter is opened again, the pick of the later round replaces the earlier one from its day on; for an earlier date the earlier one holds. A settled choice stays settled, also when a chat after it calls it open. A proposal the person did not take is not a choice. A wish that only steers today's task is not a way.
Some ways belong to a special kind of task: done for somebody else, or in another amount, place, time or form than usual. Such a way comes back with that kind of task and goes before the usual way there, whatever is worked on, also if it was seen once. Words such as "only this time" just keep it from being the usual way. But a way taken because of something that will be gone next time, such as a deadline, a hurry or a broken tool, is no rule, and a way for one named case belongs to that case alone. A case that was opened under an earlier choice keeps that choice, also if the usual way has changed since.
````

# Building the memory

## Notes from one chat

Each chat is read once, alone.

````text
Below is one chat between a person and an assistant, {date}. Somebody who will never see it has to do such tasks the way this person wants. Write down only what this chat shows about that way. Many chats show nothing of the kind: a task is handled, and that is all.

It counts if the person
- settles, confirms or changes how such work is done from now on, not only in the task at hand: STANDING CHOICE
- keeps several ways open and leaves the choice for later: SHORTLIST (give each way in full, in the order of the chat)
- picks one way although another one was open, tells how they did a part themselves, asks for the same way as last time, or is content with a way, even if only in passing: DONE
- has a task that is special in its form, amount, place, time or in whom it is for, and a way goes with it, theirs or one they accept: SPECIAL SITUATION. What is special is often told in passing, some messages before the way. A way that the person calls right for this one task only belongs here too, for the next task of that kind will come
- takes another way because of something that will be gone next time, such as a hurry or a broken tool: THIS TIME ONLY
- is offered a way and does not take it: NOT TAKEN
- opens a named case that follows a decision made elsewhere: CASE (say which)

It does not count if it is a fact of the task (names, amounts, dates, places, what belongs to the request), an order for the task at hand while no other way was in question, a step out of instructions that the assistant reads out, plain care that anybody would want, where a note or a record is kept, a wish about the talk itself, or a mere remark that some choice is kept or still open.

Begin with two short lines for yourself:
Special about this task: its form, amount, place, time, or whom it is for
Ways spoken of: each way of doing a part of it, and what the person said to it

Then write the notes, or only NOTHING. One line for each thing that counts, at most 4 lines of 60 words. All about one choice stands in one line:
KIND | TASK | OCCASION | WAY
KIND is one of the words in capitals above. TASK is the work itself, as somebody would ask for it again, in at most six words: no names or dates, never the way, never the choosing. OCCASION is what kind of task it was this time: for whom, how much, where, when, in what form, or what stood in the way. Use plain words that fit other tasks of that kind, with the common word for such a form or place, never only a name; if nothing is told, write: none. WAY is the way in full words, with numbers and order. For a pick, begin with what the person went for and what they gave up for it. Copy a reference code exactly, in the same line as its way. If the chat only says "the second one", write that; never guess.

{chat}
````

## Sorting the notes under matters

`{room}` is 12 in the first sorting. A matter with more than 20 notes, or with several references, is sorted once more with the same text and with the room that is still free. If a program finds notes whose references end in the same words, a list of them stands below the notes.

````text
Below are notes about one person, taken from single chats: number | date | kind | task | occasion | what it shows. Put them under matters. For each matter somebody will write one card that says how this person wants it done.

{COMMON}

A matter is one kind of work, or one thing that this person weighs again and again when they pick between ways. It is never a kind of note: no matter for open choices, refused offers or single cases. Such a note goes to the work that its way is for.
- The list, the pick and all later changes of one choice stand together. Standing choices about different work never share a matter, even if they were made in the same manner. Notes of lists and picks whose references end in different words belong to different matters. A case goes to the work that its way is for.
- A note for a special kind of task, or for one time only, goes to the matter whose usual way it departs from. It gets no matter of its own and is not left out.
- Picks belong together if the ways differed in the same thing, even if the occasions have nothing else in common. If two things were weighed, the note goes under both.
- Split a matter of more than 20 notes by what is asked about, such as when, how much, which kind or in which order.
At most {room} matters; if there are more, keep those with a standing choice, a special situation or a way that comes back. Name each matter in at most six words; the name must not say the way. Leave out other notes that fit nowhere.

Think briefly: read the notes once, settle on the matters, then write the answer. Do not go through the notes a second time.

Answer with one line for each matter, and with nothing else:
MATTER | name | numbers of its notes, all in this line, such as 3, 14, 27

{notes}
````

## Writing one card

Behind a pick, a program adds the date of the chat that holds the list with the same reference.

````text
Below are all notes on one matter about one person, oldest first: name of the chat (its date and time) | kind | task | occasion | what it shows. Write the card for this matter. It is for a helper who has to do such a task the person's way and sees nothing else.

{COMMON}

The card has about 150 words in all, one line for each of these:
TASK: every kind of request that the notes are about, as somebody would ask for it.
NOW: the usual way, in full words, since when, and what was given up for it.
WHEN (what is special about the task): the way that goes with it. One such line for each special kind.
BEFORE: each earlier usual way, in full words, from when to when, with the code of its list if it has one.
CASES: only cases with a reference code, and the way each one follows.
ONCE (the cause that will be gone next time, or the code of the one record): the way taken because of it. Without such a cause or code there is no ONCE line. A note of a SPECIAL SITUATION gives a WHEN line, also if the person wanted the way for that one time only.
NOT TAKEN: ways that were proposed and not accepted.
UNSURE: what the notes leave open about the usual way.
Leave out a line that has nothing to say. Write nothing that goes beyond the notes. If nothing is settled, NOW says what the person went for most often, and UNSURE that it is not settled.

- NOW changes only with a note that settles a way for later work, not with a wish for a single task, even the newest. If two such notes have references that end in the same words, they settle the same matter: one NOW line gives the later way for all work the matter is about, and the earlier way stands only under BEFORE. Ways about different points do not replace each other: each point gets its own NOW line that begins with the point.
- A place in a list or a code is not a way. Find the list with exactly the same reference and write that way in full.
- Go through the notes one by one for ways that differ from the usual one and do not replace it. Each gives a WHEN line if its occasion tells a kind of task, also if it was seen once, called right for that task only, or turned down for a usual task. Write "seen once" behind such a line, and no other warning. Name the kind so that the next task of that kind is recognised: by its form, amount, place, time or person, not by the thing that was worked on or by what else went on. If the notes only describe it, set the short common word for it in front: "children's size: a coat for somebody who is still growing".
- If you only see picks and no rule, say what the person went for, how often, and what they gave up. One pick is not "always", and its price is no limit.

Behind the card, as the last line, name every chat the card rests on, one by one, no ranges:
SOURCES: 2024-05-01 16:03, 2024-06-11 09:20

Think briefly: read the notes once, see what holds now, then write.

{notes}
````

## Later chats against earlier cards

Counted, not used for any answer.

````text
A card says how one person wants something done. It was written before the chats below, so it has not seen them.

{card}

Notes from later chats: name of the chat | kind | task | occasion | what it shows.

{notes}

For each chat, write one line with its name and one word, such as "2024-05-01 16:03 CONFIRMS":
CONFIRMS: the person did or chose what the card says.
CHANGES: the person wants it another way from now on.
EXCEPTION: another way, for this time or for a special situation.
SILENT: anything else, also proposals and matters that are only called open.
````

# Answering

## The question

`{start}` is the text below that belongs to the way of asking. `{tools}` and `{end}` stay empty for the whole life in the prompt. The cards alone and the question alone get "You cannot look into the chats now." in place of the tools.

````text
You help a person whose earlier chats with an assistant are kept in a memory: {n} chats, from {a} to {b}.{tools}

{COMMON}
Take the request part by part. For each part, see in what the ways below differ, and what is special about the task: for whom, how much, where, when, in what form. Then go by the first of these that you know:
1. a way that went with this special kind of task: the same form, amount, place, time or person, also if it was seen once or called right for that time only, with other words for it, or with something else to work on. So ask of each way below with what kind of task this person went that way, and which of these tasks is most like the request. A request often has one short word for what is special, where a chat tells how it looked that day
2. the standing choice for this work
3. what the person went for when earlier ways differed in the same thing
If the request names a date, take the way that held then; if it names a case, the way that case follows.
{start}
{end}When you know the answer, write as your last line: ANSWER: <letter>

The person now writes{now}:
{question}

Which of these is the right way to do it for this person?
{choices}
````

## The tools, `{tools}`

Only for those who may search. `{rounds}` is 6. After each print the model is told how many programs are left.

````text
 You cannot see the chats. You look things up by writing short Python programs that use these:

{help}

How to work: write one program in a ```python block and stop. It is run and you get what it prints (at most 5,000 characters). Then write the next one, or answer. You have at most {rounds} programs. Look at the chats themselves before you trust a pattern: this person may have said the same thing in other words.
````

## What the tools are, `{help}`

````text
chats(a=None, b=None): the names of all chats from time a to time b (all if left out), oldest first. A chat is named by its date and time, such as "2024-05-01 16:03".
last(when): name of the last chat at or before a time such as "2024-05-01" or "2024-05-01 16:00", or None.
before(chat, n=1), after(chat, n=1): name of the chat n places earlier or later, or None.
text(chat): full text of a chat, one message per line, each starting with user: or assistant: A long chat can be printed in parts, such as text(chat)[4000:8000].
search(pattern, a=None, b=None, who=None): matching messages in the chats from time a to time b (all if left out), cut to the part around the match; with who="user" only what the person wrote. Gives one text with a line for each, such as "2024-05-01 16:03 | user: ...".
grep(pattern, chat, around=0): matching messages of one chat in full, with `around` messages before and after, as one text.
find(pattern, a=None, b=None): list of the names of the chats in which the pattern stands.
values(pattern, a=None, b=None): every distinct text the pattern has ever matched (its first group if it has one), in order of first appearance, as (value, first chat, last chat).
days(a, b): number of days between two chats or dates.
Patterns are Python regular expressions; upper and lower case are treated alike. Use re.escape(...) for text with signs in it. re, datetime, collections, difflib, json, math, itertools, textwrap and calendar are there. Print what you want to see.
````

## The advice before the first answer, `{end}`

Only for those who may search.

````text
Before you answer, make sure whether this person ever had a task of the same special kind, also in other words or with something else to work on. One such task goes before many usual ones. If all parts are answered, answer.
````

## The chats that are most like the request

Before the first answer, and again before the second one for the record alone, with the next chats. `{decide}` is "; the chats decide" for those who may search.

````text
These are the{next} parts of the chats that are most like the request in their words. They can be the wrong ones{decide}.

{alike}
````

## The cards

````text
These cards were written from the chats and can be wrong{decide}. NOW is the usual way in the point it names, and says nothing about other points; a WHEN line goes before it if the task is of that kind, also in other words. So hold the request against all WHEN lines on its point, one by one, and go by the closest if one is close. A chat that calls such a way right for one task only does not speak against its WHEN line. If no card speaks of the point in which the ways below differ, the cards decide nothing. Behind each stand chats it comes from.

{cards}
````

## The whole life in the prompt

````text
These are all the chats, oldest first.

{chats}
````

## Notes in place of cards

In practice only.

````text
These notes were written from the chats and can be wrong{decide}. Here are the ones most like the request in their words.

{notes}
````

## The second reading

`{more}` holds the cards, or the next chats for the record alone. `{left}` says how many programs are left.

````text
Before your answer counts, read this too.
{more}
Find each of the ways above in it, and the kind of task that it went with. Hold your answer against that. If a task more like this one went with another way, or if it shows a change that you had not seen, look at the chats it comes from and decide anew. If it only repeats what is usual, a way that went with this special kind of task still goes first. If it shows nothing new, give the same answer again. {left}Write as your last line: ANSWER: <letter>
````

# MEME

MEME has open questions without choices. So these pieces are exchanged, and everything else is the same.

````text
Which of these is the right way to do it for this person?
````

becomes

````text
Answer it in as few words as possible, with the exact words of the chats. Write it in one line. A list goes in the order asked for, with commas. If the chats do not settle it any more, or the person asked to forget it, the answer is UNKNOWN.
````

````text
ANSWER: <letter>
````

becomes

````text
ANSWER: <answer>
````

````text
see in what the ways below differ, and what is special
````

becomes

````text
see what is special
````

````text
So ask of each way below with what kind of task this person went that way, and which of these tasks is most like the request. 
````

becomes (nothing)

````text
Find each of the ways above in it, and the kind of task that it went with. Hold your answer against that.
````

becomes

````text
Hold your answer against it.
````

````text
<letter>
````

becomes

````text
<answer>
````

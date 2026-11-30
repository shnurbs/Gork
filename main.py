import discord
from discord.ext import commands
import logging
from dotenv import load_dotenv
import os
import re
import random
from markov_builder import load_and_combine_models
import difflib
import markovify
import webserver

load_dotenv()
token = os.getenv('DISCORD_TOKEN')

STOP_WORDS = {
    "what", "when", "where", "who", "why", "how", "is", "are", "was", "were",
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "about", "can", "you", "tell", "me", "do", "does"
}

handler = logging.FileHandler(filename='discord.log', encoding='utf-8', mode='w')
intents = discord.Intents.default()
intents.message_content = True

bot = commands.Bot(command_prefix='', intents=intents)

def build_vocab_lookup(model):
    vocab_map = {}
    for state_tuple in model.chain.model.keys():
        for word in state_tuple:
            if not word.startswith("_"):
                vocab_map.setdefault(word.lower(), set()).add(word)
    return {k: list(v) for k, v in vocab_map.items()}

def generate_reply(model, vocab_map, user_question, fuzzy_cutoff=0.8):
    """Generates a reply using exact keyword matches first, then fuzzy matches."""
    raw_words = re.findall(r'\b[a-zA-Z]{3,}\b', user_question.lower())
    keywords = [w for w in raw_words if w not in STOP_WORDS]
    random.shuffle(keywords)

    # 1. Try EXACT matches first (fast O(1) lookup)
    exact_seeds = []
    for word in keywords:
        if word in vocab_map:
            exact_seeds.extend(vocab_map[word])

    random.shuffle(exact_seeds)
    for seed in exact_seeds:
        try:
            response = model.make_sentence_with_start(seed, strict=False, tries=10)
            if response:
                return response
        except markovify.text.ParamError:
            continue

    # 2. Fallback to FUZZY matches if no exact keyword worked
    all_lower_words = list(vocab_map.keys())
    fuzzy_seeds = []

    for word in keywords:
        # Find up to 2 close words (cutoff=0.8 prevents wildly unrelated matches)
        close_matches = difflib.get_close_matches(word, all_lower_words, n=2, cutoff=fuzzy_cutoff)
        for match in close_matches:
            fuzzy_seeds.extend(vocab_map[match])

    for seed in fuzzy_seeds:
        try:
            response = model.make_sentence_with_start(seed, strict=False, tries=10)
            if response:
                return response
        except markovify.text.ParamError:
            continue

    # 3. Final fallback: Generate a completely random sentence
    fallback = model.make_sentence(tries=100)
    return fallback if fallback else "I have no words for that."

gork_model = load_and_combine_models()
gork_vocab = build_vocab_lookup(gork_model)

@bot.event
async def on_ready():
    print(f"we are reaedy to go in, {bot.user.name}")

@bot.event
async def on_message(message):
    print(f"Saw message: '{message.content}' | Mentions: {message.mentions}")
    if message.author.bot:
        return

    user_mentioned = bot.user in message.mentions
    bot_role_mentioned = any(
        role in message.guild.me.roles and role.is_bot_managed()
        for role in message.role_mentions
    )

    if user_mentioned or bot_role_mentioned:
        clean_prompt = message.content.replace(f"<@{bot.user.id}>", "").strip()
        print("i have been mentioned")
        message_text = generate_reply(gork_model, gork_vocab, clean_prompt).lower().capitalize()
        await message.channel.send(message_text)

    await bot.process_commands(message)

webserver.keep_alive()
bot.run(token, log_handler=handler, log_level=logging.DEBUG)
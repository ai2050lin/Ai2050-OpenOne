"""Independent sentence pairs. No pilot or P4776 sentences."""
bank="""I bought tickets to a violin concert|I baked a tray of cinnamon rolls
She played an electric guitar|She seasoned the chicken with salt
They sang in a gospel choir|They ate a bowl of lentil soup
He composed an orchestral overture|He served buttered corn
We recorded a pop album|We ate toasted cheese sandwiches
My daughter practices the oboe|My daughter baked an orange cake
I heard a lovely cello solo|I tried grilled prawns
Our band rehearsed a new ballad|Our family roasted a turkey
Her voice carried the melody|Her stew needed more pepper
We sang the chorus twice|We ate noodles with mushrooms
The quartet played a waltz|The cafe served apple pancakes
I bought a new drum kit|I sliced a loaf of rye bread
I learned to read sheet music|I learned to bake sourdough bread
We listened to a saxophone solo|We feasted on beef tacos
She joined the opera company|She fried potatoes for breakfast
They tuned the piano yesterday|They baked chocolate brownies
My favorite instrument is the trumpet|My favorite snack is a pear
He performed a guitar solo|He prepared a tomato salad
I sang the bass line|I ordered a ham sandwich
Our orchestra played Beethoven|Our family ate roast lamb
We wrote a song together|We shared a plate of dumplings
The conductor rehearsed the string section|The chef cooked green beans
The band played a jazz standard|The cook prepared fried rice
She sang a folk song|She made a cherry tart
I practiced scales on the flute|I scrambled eggs for brunch
I heard a clarinet concerto|I tasted fresh goat cheese
They played guitars on stage|They ate waffles with syrup
We listened to a blues singer|We tasted the onion soup
The vocalist sang a high note|The waiter served a fruit platter
My son recorded his first song|My son grilled a tuna steak
I played a chord on the organ|I added carrots to the stew
We went to a rock concert|We enjoyed spicy tomato pasta
The drummer played a new rhythm|The diner served hot pancakes
We heard an opera singer|We ate a plate of sushi
I studied classical piano|I cooked a lamb curry
He strummed the banjo|He grilled a beef burger
She composed a string quartet|She cooked a spinach omelet
They sang a birthday song|They ate a slice of peach pie
The orchestra performed a new symphony|The restaurant served fresh lobster
I played jazz on the piano|I boiled spaghetti for lunch
He learned a new melody|He roasted a leg of lamb
We recorded the backing vocals|We made banana bread
The violinist performed on stage|The chef grilled vegetables
I rehearsed my saxophone part|I ate a turkey sandwich
My aunt plays the accordion|My aunt makes potato salad
She performed a piano duet|She baked a lemon pie
We sang at a choir festival|We shared a cheese platter
He played drums in a band|He ate a steak with fries
She played a harp concerto|She baked fresh rolls
I heard a trumpet fanfare|I enjoyed chicken soup
We practiced the harmony parts|We cooked fish with garlic
The singer released a new single|The bakery sold blueberry pies
The guitarist tuned his instrument|The chef fried an egg
They played a lively symphony|They prepared a shrimp salad
We sang an opera duet|We sliced a chocolate cake
I performed at a jazz festival|I ate a bowl of oatmeal
She practiced a violin solo|She grilled a chicken breast
I played the tuba in a brass band|I cooked bacon in a frying pan
We sang in a church choir|We baked a batch of cookies
My cousin plays the bass guitar|My cousin makes pumpkin soup
I bought a classical guitar|I bought a loaf of wheat bread
They recorded a new symphony|They made a vegetable curry
We listened to a famous pianist|We shared a mushroom pizza
I played the flute in an orchestra|I ate a slice of watermelon""".splitlines()
assert len(bank)==64 and len(set(q for pair in bank for q in pair.split('|')))==128

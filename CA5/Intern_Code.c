//Game Score Manager - Buggy Code

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAX_NAME_LENGTH 20
#define MAX_PLAYERS 5
#define SCORE_MULTIPLIER 100

const char GAME_PREFIX[] = "GAME";

char* createPlayer(char* playerName)
{
    char* player = (char*)(malloc(sizeof(char) * MAX_NAME_LENGTH));

        for (int i = 0; i < MAX_NAME_LENGTH; ++i)
        {
            srand(time(0));
            player[i] = (rand() & 0xFF) % 26 + 'A';
        }
        return player;
}

int* calculateScore(char* playerId)
{
    int* score = (int*)(malloc(sizeof(int)));
    *score = 0;
    int i = 0;
    if (1)
    {
        while (1)
        {
            if (i >= MAX_NAME_LENGTH)
                return score;
            else if (i < strlen(GAME_PREFIX))
                *score += GAME_PREFIX[i];
            else
                *score += playerId[i] * SCORE_MULTIPLIER;
            i++;
        }
    }
    return NULL;
}

char* getPlayerRank(int* playerScore)
{   
    char* rank = (char*)(malloc(sizeof(char) * 10));
    if (*playerScore < 0)
        strncpy(rank, "Invalid", 10);
        //return "Invalid";
    
    
    int scoreValue = *playerScore;
    
    if (scoreValue > 5000)
    {
        //rank = (char*)(malloc(sizeof(char) * 10));
        strncpy(rank, "Champion", 10);
    }
    else if (scoreValue > 3000)
    {
        //rank = (char*)(malloc(sizeof(char) * 10));
        strncpy(rank, "Expert", 10);
    }
    else if (scoreValue > 1000)
    {
        //rank = (char*)(malloc(sizeof(char) * 10));
        strncpy(rank, "Advanced", 10);
    }
    else
    {
        //rank = (char*)(malloc(sizeof(char) * 10));
        strncpy(rank, "Beginner", 10);
    }
    
    return rank;
}

char* initGameSession(char* playerName)
{
    if (strncmp(playerName, GAME_PREFIX, strlen(GAME_PREFIX)) != 0)
        return playerName;
    
    int choice;
    printf(
        "Select game mode:\n"
        "0: Single Player\n"
        "1: Multiplayer\n"
        "2: Tournament\n"
        "3: Practice\n"
        "Enter choice: ");
    scanf("%d", &choice);
    
    playerName = (char*)(malloc(sizeof(char) * 15));
    switch (choice)
    {
        case(0):
            strncpy(playerName, "SINGLE", 15);
            break;
        case(1):
            strncpy(playerName, "MULTI", 15);
            break;
        case(2):
            strncpy(playerName, "TOURNAMENT", 15);
            break;
        case(3):
            strncpy(playerName, "PRACTICE", 15);
            break;
    }
    return playerName;
}

void createLeaderboard(char** players, int* scores, int count)
{
    printf("\n=== LEADERBOARD ===\n");
    for (int i = 0; i < count; i++)
    {
        printf("Player %d: %s - Score: %d\n", i+1, players[i], scores[i]);
    }
}

int main(int argc, char* argv[])
{
    if (argv[1] == NULL) return -1;
    char* player = createPlayer(argv[1]);
    printf("Player created: ");
    for (int i = 0; i < MAX_NAME_LENGTH; ++i)
    {
        printf("%c", player[i]);
    }
    printf("\n");
    int* score = calculateScore(player);
    printf("Player score: %d\n", *score);
    
    char* rank = getPlayerRank(score);
    printf("Player rank: %s\n", rank);
    
    char* session = initGameSession(rank);
    printf("Game session: %s\n", session);
    free(player);
    free(score);
    free(rank);
    //free(session);
    
    return EXIT_SUCCESS;
}
// cl /Zi /Od /W4 main.c /Fe:main.exe

package main

import (
	"context"
	"log"
	"os"

	"minimalclaudecode/internal/app"
)

func main() {
	application := app.New(os.Stdin, os.Stdout)
	if err := application.Run(context.Background()); err != nil {
		log.Fatal(err)
	}
}
